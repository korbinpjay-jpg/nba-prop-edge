"""
NBA Prop Edge — local app.

Pulls NBA player-prop lines (plus game spreads/totals) from The Odds API, pulls game
logs, the injury report and every team's box-score totals from ESPN, builds an
adjusted statistical estimate for every prop, and serves a page at
http://127.0.0.1:8765 that ranks props against PrizePicks break-even rates.

Standard library only. Run:  python app.py
"""
import json
import math
import os
import re
import statistics
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("DATA_DIR") or os.path.join(HERE, "data")  # hosts: point DATA_DIR at a persistent disk
SB_DIR = os.path.join(DATA, "scoreboard")
os.makedirs(SB_DIR, exist_ok=True)
CONFIG_PATH = os.path.join(DATA, "config.json")
PICKS_PATH = os.path.join(DATA, "picks.json")
IDS_PATH = os.path.join(DATA, "espn_ids.json")
ODDS_CACHE_PATH = os.path.join(DATA, "odds_cache.json")
HISTORY_PATH = os.path.join(DATA, "line_history.json")

PORT = 8765
ODDS_BASE = "https://api.the-odds-api.com/v4/sports/basketball_nba"
ESPN_GAMELOG = "https://site.web.api.espn.com/apis/common/v3/sports/basketball/nba/athletes/{id}/gamelog"
ESPN_SEARCH = "https://site.web.api.espn.com/apis/search/v2?query={q}&limit=10&type=player"
ESPN_INJURIES = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
ESPN_SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={d}"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) NBAPropEdge/2.0"

# Odds API market key -> (label, ESPN stat parts summed, distribution)
MARKETS = {
    "player_points": ("Points", ["points"], "normal"),
    "player_rebounds": ("Rebounds", ["totalRebounds"], "count"),
    "player_assists": ("Assists", ["assists"], "count"),
    "player_threes": ("3-PT Made", ["threes"], "count"),
    "player_points_rebounds_assists": ("Pts+Rebs+Asts", ["points", "totalRebounds", "assists"], "normal"),
    "player_points_rebounds": ("Pts+Rebs", ["points", "totalRebounds"], "normal"),
    "player_points_assists": ("Pts+Asts", ["points", "assists"], "normal"),
    "player_rebounds_assists": ("Rebs+Asts", ["totalRebounds", "assists"], "count"),
    "player_blocks": ("Blocks", ["blocks"], "count"),
    "player_steals": ("Steals", ["steals"], "count"),
    "player_turnovers": ("Turnovers", ["turnovers"], "count"),
}
TEAM_COMPS = ("points", "totalRebounds", "assists", "threes")  # components ESPN team box scores give us
DEFAULT_CONFIG = {
    "api_key": "",
    "markets": ["player_points", "player_rebounds", "player_assists", "player_points_rebounds_assists"],
    "include_dfs": True,     # adds region us_dfs (PrizePicks lines when available); doubles prop credit cost
    "hours_ahead": 30,
    "cache_minutes": 20,
}
NICKNAMES = {"herb": "herbert", "nic": "nicolas", "cam": "cameron", "mo": "mohamed", "alex": "alexandre",
             "nick": "nicholas", "mike": "michael", "chris": "christopher", "matt": "matthew", "greg": "gregory",
             "tim": "timothy", "kenny": "kenneth", "ron": "ronald", "jj": "jaren", "pj": "paul", "og": "ogugua"}
DFS_HINTS = ("prizepicks", "underdog", "dfs", "pick6", "betr", "sleeper", "dabble", "chalkboard", "parlayplay")

_lock = threading.Lock()
_gamelog_mem = {}   # espn_id -> (fetched_at, parsed)
_misc_mem = {}      # name -> (fetched_at, value)


# ---------------------------------------------------------------- utilities
def load_json(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def get_config():
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(load_json(CONFIG_PATH, {}))
    if os.environ.get("ODDS_API_KEY"):
        cfg["api_key"] = os.environ["ODDS_API_KEY"]
    return cfg


def http_get(url, timeout=20):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8")), dict(r.headers)


def norm_name(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = re.sub(r"[.'`]", "", s.lower())
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


def team_key(name):
    """'Los Angeles Clippers' and 'LA Clippers' -> 'clippers'."""
    return norm_name(name).split(" ")[-1] if name else ""


def parse_time(s):
    s = s.replace("Z", "+00:00")
    if re.search(r"T\d\d:\d\d\+", s):  # ESPN sometimes omits seconds
        s = s.replace("+", ":00+", 1)
    return datetime.fromisoformat(s)


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def cached(name, max_age, fn):
    hit = _misc_mem.get(name)
    if hit and time.time() - hit[0] < max_age:
        return hit[1]
    val = fn()
    _misc_mem[name] = (time.time(), val)
    return val


# ---------------------------------------------------------------- ESPN: players
def espn_id_for(name):
    key = norm_name(name)
    with _lock:
        ids = load_json(IDS_PATH, {})
    if ids.get(key):
        return ids[key]
    def nba_players(query):
        data, _ = http_get(ESPN_SEARCH.format(q=urllib.parse.quote(query)))
        out = []
        for block in data.get("results", []):
            if block.get("type") != "player":
                continue
            for c in block.get("contents", []):
                m = re.search(r"~a:(\d+)", c.get("uid", ""))
                if c.get("defaultLeagueSlug") == "nba" and m:
                    out.append((norm_name(c.get("displayName", "")), m.group(1)))
        return out

    found = None
    cands = nba_players(key)  # suffixes like "Jr" already stripped
    exact = [i for n, i in cands if n == key]
    if exact:
        found = exact[0]
    else:
        # nickname fallback ("Herb Jones" -> "Herbert Jones"): same last name, first names share a prefix
        first, last = key.split(" ")[0], key.split(" ")[-1]
        longer = NICKNAMES.get(first)
        extra = nba_players(f"{longer} {last}") if longer else nba_players(last)
        if longer:
            first = longer
        for n, i in cands + extra:
            nf, nl = n.split(" ")[0], n.split(" ")[-1]
            if nl == last and (nf.startswith(first) or first.startswith(nf)):
                found = i
                break
        if found is None and len(cands) == 1:
            found = cands[0][1]
    if found:  # don't cache misses, so a later ESPN update can still match
        with _lock:
            ids = load_json(IDS_PATH, {})
            ids[key] = found
            save_json(IDS_PATH, ids)
    return found


def _parse_gamelog(data):
    names = data.get("names", [])
    meta = data.get("events", {})
    games = []
    for st in data.get("seasonTypes", []):
        if "Regular Season" not in st.get("displayName", "") and "Postseason" not in st.get("displayName", ""):
            continue  # preseason excluded
        for cat in st.get("categories", []):
            for ev in cat.get("events", []):
                row = dict(zip(names, ev.get("stats", [])))
                m = meta.get(ev.get("eventId"), {})

                def num(k):
                    v = row.get(k, "0")
                    try:
                        return float(str(v).split("-")[0])
                    except ValueError:
                        return 0.0

                away = m.get("atVs") == "@"
                g = {
                    "id": ev.get("eventId"),
                    "date": m.get("gameDate"),
                    "opp": (m.get("opponent") or {}).get("abbreviation", ""),
                    "home": not away,
                    "team_id": m.get("awayTeamId") if away else m.get("homeTeamId"),
                    "opp_id": m.get("homeTeamId") if away else m.get("awayTeamId"),
                    "minutes": num("minutes"),
                    "points": num("points"),
                    "totalRebounds": num("totalRebounds"),
                    "assists": num("assists"),
                    "threes": num("threePointFieldGoalsMade-threePointFieldGoalsAttempted"),
                    "blocks": num("blocks"),
                    "steals": num("steals"),
                    "turnovers": num("turnovers"),
                }
                if g["date"] and g["minutes"] > 0:
                    games.append(g)
    games.sort(key=lambda g: g["date"], reverse=True)  # most recent first
    return games


def gamelog(espn_id, max_age=3600):
    now = time.time()
    hit = _gamelog_mem.get(espn_id)
    if hit and now - hit[0] < max_age:
        return hit[1]
    cur, _ = http_get(ESPN_GAMELOG.format(id=espn_id))
    current = _parse_gamelog(cur)
    season = None
    for f in cur.get("filters", []):
        if f.get("name") == "season":
            season = int(f.get("value"))
    prev = []
    if season:
        try:
            p, _ = http_get(ESPN_GAMELOG.format(id=espn_id) + f"?season={season - 1}")
            prev = _parse_gamelog(p)
        except (urllib.error.URLError, ValueError, TimeoutError):
            prev = []
    out = {"current": current, "previous": prev, "season": season}
    _gamelog_mem[espn_id] = (now, out)
    return out


# ---------------------------------------------------------------- ESPN: injuries
def injuries():
    """espn athlete id -> {status, comment, team_id, name}"""
    def fetch():
        data, _ = http_get(ESPN_INJURIES)
        out = {}
        for team in data.get("injuries", []):
            tid = str(team.get("id"))
            for i in team.get("injuries", []):
                ath = i.get("athlete", {})
                aid = None
                for ln in ath.get("links", []):
                    m = re.search(r"/id/(\d+)", ln.get("href", ""))
                    if m:
                        aid = m.group(1)
                        break
                if aid:
                    out[aid] = {"status": i.get("status"), "comment": i.get("shortComment") or "",
                                "team_id": tid, "name": ath.get("displayName", "")}
        return out
    return cached("injuries", 600, fetch)


# ---------------------------------------------------------------- ESPN: team box scores
def _scoreboard_day(day, today):
    path = os.path.join(SB_DIR, day + ".json")
    if os.path.exists(path):
        return load_json(path, [])
    data, _ = http_get(ESPN_SCOREBOARD.format(d=day))
    games, all_final = [], True
    for e in data.get("events", []):
        if (e.get("season") or {}).get("type") != 2:
            continue  # regular season only
        comp = e["competitions"][0]
        if comp["status"]["type"].get("name") != "STATUS_FINAL":
            all_final = False
            continue
        teams = []
        for c in comp["competitors"]:
            st = {s["name"]: s.get("displayValue") for s in c.get("statistics", [])}

            def f(k):
                try:
                    return float(st.get(k) or 0)
                except ValueError:
                    return 0.0
            teams.append({"id": c["team"]["id"], "name": c["team"]["displayName"], "home": c["homeAway"] == "home",
                          "points": f("points"), "totalRebounds": f("rebounds"), "assists": f("assists"),
                          "threes": f("threePointFieldGoalsMade"), "fga": f("fieldGoalsAttempted"),
                          "fta": f("freeThrowsAttempted")})
        if len(teams) == 2:
            games.append({"id": e["id"], "date": e["date"], "teams": teams})
    if all_final and day < today:
        save_json(path, games)
    return games


def team_stats():
    """Per-team averages for and against, plus league averages, from every final regular-season game."""
    def build():
        now = datetime.now(timezone.utc) - timedelta(hours=5)  # roughly US Eastern
        start_year = now.year if now.month >= 9 else now.year - 1
        d = datetime(start_year, 10, 15)
        days = []
        while d.date() < now.date():
            days.append(d.strftime("%Y%m%d"))
            d += timedelta(days=1)
        today = now.strftime("%Y%m%d")
        with ThreadPoolExecutor(max_workers=8) as pool:
            all_days = list(pool.map(lambda x: _safe(_scoreboard_day, x, today, default=[]), days))
        teams = {}
        for games in all_days:
            for g in games:
                a, b = g["teams"]
                for me, op in ((a, b), (b, a)):
                    t = teams.setdefault(me["id"], {"id": me["id"], "name": me["name"], "n": 0,
                                                    "for": {}, "against": {}, "pace": 0.0})
                    t["n"] += 1
                    for k in TEAM_COMPS:
                        t["for"][k] = t["for"].get(k, 0) + me[k]
                        t["against"][k] = t["against"].get(k, 0) + op[k]
                    t["pace"] += (me["fga"] + 0.44 * me["fta"] + op["fga"] + 0.44 * op["fta"]) / 2
        league = {k: 0.0 for k in TEAM_COMPS}
        n_tot = 0
        for t in teams.values():
            for k in TEAM_COMPS:
                league[k] += t["for"][k]
                t["for"][k] /= t["n"]
                t["against"][k] /= t["n"]
            t["pace"] /= t["n"]
            n_tot += t["n"]
        if n_tot:
            league = {k: v / n_tot for k, v in league.items()}
        by_key = {team_key(t["name"]): tid for tid, t in teams.items()}
        return {"teams": teams, "league": league, "by_key": by_key}
    return cached("team_stats", 3 * 3600, build)


def _safe(fn, *a, default=None):
    try:
        return fn(*a)
    except Exception:
        return default


# ---------------------------------------------------------------- model
def stat_values(games, parts):
    return [sum(g[p] for p in parts) for g in games]


def decay_weights(n, half_life):
    return [0.5 ** (i / half_life) for i in range(n)]


def weighted_moments(xs, half_life=10.0):
    if not xs:
        return None, None, 0.0
    ws = decay_weights(len(xs), half_life)
    sw = sum(ws)
    mu = sum(w * x for w, x in zip(ws, xs)) / sw
    var = sum(w * (x - mu) ** 2 for w, x in zip(ws, xs)) / sw
    n_eff = sw * sw / sum(w * w for w in ws)
    if n_eff > 1:
        var *= n_eff / (n_eff - 1)
    return mu, var, n_eff


def wmean(xs, half_life=10.0):
    return weighted_moments(xs, half_life)[0]


def build_model(log, market, ctx=None):
    """
    Baseline: recency-weighted mean/variance (half-life 10 games), shrunk toward last season.
    Then multiplicative adjustments for tonight's context (each shrunk by its sample size and capped).
    """
    label, parts, dist = MARKETS[market]
    cur_g, prev_g = log["current"], log["previous"]
    cur = stat_values(cur_g, parts)
    prev = stat_values(prev_g, parts)
    mu_c, var_c, n_c = weighted_moments(cur)
    mu_p, var_p, _ = weighted_moments(prev, half_life=40.0)
    K = 8.0  # last season counts as ~8 current games of evidence (regression to the mean)
    if mu_c is None and mu_p is None:
        return None
    if mu_c is None:
        mu, var, n = mu_p, var_p, 0.0
    elif mu_p is None:
        mu, var, n = mu_c, var_c, n_c
    else:
        w = n_c / (n_c + K)
        mu = w * mu_c + (1 - w) * mu_p
        var = w * var_c + (1 - w) * var_p
        n = n_c
    mu_base = mu

    # component means (for weighting combo stats)
    comp_mu = {}
    for p in parts:
        v = wmean([g[p] for g in cur_g]) if cur_g else None
        if v is None:
            v = wmean([g[p] for g in prev_g], 40.0) or 0.0
        comp_mu[p] = max(v, 0.01)

    def comp_weighted(ratios):
        num = sum(comp_mu[p] * ratios.get(p, 1.0) for p in parts)
        return num / sum(comp_mu.values())

    adj = []
    var_mult = 1.0
    flags = []

    def add(kind, factor, detail, lo=0.85, hi=1.15):
        f = clamp(factor, lo, hi)
        if abs(f - 1) >= 0.005:
            adj.append({"kind": kind, "factor": round(f, 4), "detail": detail})

    mins = [g["minutes"] for g in cur_g]
    w_min = wmean(mins) if mins else None
    team_id = cur_g[0]["team_id"] if cur_g else (prev_g[0]["team_id"] if prev_g else None)

    if ctx is not None:
        # --- minutes projection (role changes show up in minutes first)
        if len(mins) >= 5 and w_min:
            l5 = sum(mins[:5]) / 5
            proj = 0.6 * l5 + 0.4 * w_min
            add("Minutes", (proj / w_min) ** 0.75, f"projected {proj:.1f} min (L5 {l5:.1f}, weighted {w_min:.1f})", 0.85, 1.12)

        # --- teammates ruled out: usage moves to the players left
        inj = ctx.get("injuries", {})
        ts = ctx.get("team_stats") or {}
        team = (ts.get("teams") or {}).get(team_id) if team_id else None
        # All of tonight's absent rotation players are treated as ONE combined absence, so two
        # teammates who missed the same games aren't counted twice.
        ws = decay_weights(len(cur_g), 10.0)
        prior_gain, played_any, names = 0.0, set(), []
        for tm in ctx.get("teammates_out", []):
            t_cur = tm["log"]["current"]
            if not t_cur:
                continue  # hasn't played all season -> already absent from this player's numbers
            t_min = sum(g["minutes"] for g in t_cur) / len(t_cur)
            if t_min < 18:
                continue
            played = {g["id"] for g in t_cur}
            f_with = (sum(w for g, w in zip(cur_g, ws) if g["id"] in played) / sum(ws)) if cur_g else 1.0
            if f_with < 0.05:
                continue  # he's been out nearly every game already: baseline already reflects it
            # prior: share of team production that frees up, ~40% of it flowing proportionally
            ratios = {}
            for p in parts:
                if team and p in TEAM_COMPS and team["for"].get(p):
                    s = clamp((sum(g[p] for g in t_cur) / len(t_cur)) / team["for"][p], 0, 0.45)
                    ratios[p] = 1 + 0.4 * s / (1 - s)
            prior_gain += (comp_weighted(ratios) - 1) * f_with
            played_any |= played
            names.append(f"{tm['name']} ({t_min:.0f} mpg)")
        if names:
            prior = 1 + prior_gain
            wo = [v for g, v in zip(cur_g, cur) if g["id"] not in played_any]  # games all of them missed
            n_wo = len(wo)
            data = (sum(wo) / n_wo) / mu_c if (n_wo and mu_c) else prior
            f = (n_wo * data + 6 * prior) / (n_wo + 6)
            add("Teammates out", f, f"OUT: {', '.join(names)} — {n_wo} games without them", 0.85, 1.25)

        # --- opponent defense / scoring environment
        opp = (ts.get("teams") or {}).get(ctx.get("opp_id")) if ctx.get("opp_id") else None
        league = ts.get("league") or {}
        if opp and league:
            ratios, notes = {}, []
            shrink = opp["n"] / (opp["n"] + 10)
            for p in parts:
                if p in TEAM_COMPS and league.get(p):
                    r = 1 + (opp["against"][p] / league[p] - 1) * shrink
                    ratios[p] = r
            implied = ctx.get("implied_team_total")
            if implied and team and team["for"].get("points") and "points" in parts:
                ratios["points"] = implied / team["for"]["points"]
                notes.append(f"Vegas team total {implied:.1f} vs {team['for']['points']:.1f} avg")
            for p, r in ratios.items():
                if p != "points" or not implied:
                    nm = {"points": "pts", "totalRebounds": "reb", "assists": "ast", "threes": "3PM"}[p]
                    notes.append(f"{opp['name']} allow {(r - 1) * 100:+.0f}% {nm}")
            if ratios:
                add("Matchup", comp_weighted(ratios), "; ".join(notes), 0.85, 1.15)

        # --- blowout risk: big spreads cut starters' 4th-quarter minutes
        spread = ctx.get("team_spread")
        if spread is not None and w_min and w_min >= 28 and abs(spread) >= 9:
            add("Blowout risk", 1 - 0.007 * (abs(spread) - 8), f"spread {spread:+.1f}", 0.92, 1.0)

        # --- home / away (player's own split, heavily shrunk)
        venue_home = ctx.get("home")
        if venue_home is not None:
            allg = cur_g + prev_g
            allv = cur + prev
            vs = [v for g, v in zip(allg, allv) if g["home"] == venue_home]
            if vs and allv:
                ratio = (sum(vs) / len(vs)) / max(sum(allv) / len(allv), 0.01)
                add("Home" if venue_home else "Away", 1 + (ratio - 1) * len(vs) / (len(vs) + 25),
                    f"{len(vs)} {'home' if venue_home else 'road'} games, {(ratio - 1) * 100:+.0f}% raw split", 0.95, 1.05)

        # --- rest
        commence = ctx.get("commence")
        if commence and cur_g:
            hrs = (parse_time(commence) - parse_time(cur_g[0]["date"])).total_seconds() / 3600
            if 0 < hrs <= 30:
                add("Back-to-back", 0.975 if "points" in parts else 0.985, "played last night")
            elif hrs >= 8 * 24:
                var_mult *= 1.15
                flags.append(f"{hrs / 24:.0f} days since last game — role/minutes uncertain")

        # --- own injury status
        mine = inj.get(ctx.get("espn_id") or "")
        if mine:
            flags.append(f"{mine['status']}: {mine['comment']}")
            if mine["status"] != "Out":
                var_mult *= 1.1

    F = 1.0
    for a in adj:
        F *= a["factor"]
    F = clamp(F, 0.7, 1.35)
    mu_adj = mu_base * F
    var_adj = var * F * var_mult
    if dist == "count":
        var_adj = max(var_adj, mu_adj * 1.05, 0.25)
    else:
        var_adj = max(var_adj, 4.0)
    return {
        "dist": dist,
        "mu": round(mu_adj, 3),
        "mu_base": round(mu_base, 3),
        "var": round(var_adj, 3),
        "adjustments": adj,
        "total_factor": round(F, 4),
        "flags": flags,
        "n_cur": len(cur),
        "n_eff": round(n, 1),
        "last10": cur[:10],
        "by_game": {g["id"]: v for g, v in zip(cur_g, cur)},
        "team_id": team_id,
        "season_avg": round(sum(cur) / len(cur), 2) if cur else None,
        "l5_avg": round(sum(cur[:5]) / len(cur[:5]), 2) if cur else None,
        "min_l5": round(sum(mins[:5]) / len(mins[:5]), 1) if mins else None,
        "min_season": round(sum(mins) / len(mins), 1) if mins else None,
        "last_game": cur_g[0]["date"] if cur_g else None,
        "prev_avg": round(sum(prev) / len(prev), 2) if prev else None,
    }


# ---------------------------------------------------------------- odds
def american_to_prob(a):
    a = float(a)
    return 100.0 / (a + 100.0) if a > 0 else -a / (-a + 100.0)


def is_dfs(book_key):
    return any(h in book_key for h in DFS_HINTS)


def fetch_game_lines(key):
    """Spreads + totals for every game in one call (2 credits). Returns (lines, remaining)."""
    game_lines, remaining = {}, None
    try:
        gl, h = http_get(f"{ODDS_BASE}/odds?" + urllib.parse.urlencode(
            {"apiKey": key, "regions": "us", "markets": "spreads,totals", "oddsFormat": "american"}))
        remaining = h.get("x-requests-remaining") or h.get("X-Requests-Remaining")
        for g in gl:
            totals, home_spreads = [], []
            for bk in g.get("bookmakers", []):
                for mk in bk.get("markets", []):
                    for o in mk.get("outcomes", []):
                        if mk["key"] == "totals" and o.get("name") == "Over" and o.get("point") is not None:
                            totals.append(o["point"])
                        if mk["key"] == "spreads" and o.get("name") == g.get("home_team") and o.get("point") is not None:
                            home_spreads.append(o["point"])
            game_lines[g["id"]] = {
                "total": statistics.median(totals) if totals else None,
                "home_spread": statistics.median(home_spreads) if home_spreads else None,
            }
    except urllib.error.HTTPError:
        pass  # props still work without game lines
    return game_lines, remaining


def fetch_odds(cfg, force=False):
    cache = load_json(ODDS_CACHE_PATH, {})
    sig = json.dumps([cfg["markets"], cfg["include_dfs"], cfg["hours_ahead"]])
    key = cfg["api_key"]
    # Opening/reloading the page reuses lines up to 3 hours old; only "Pull new lines" (force) spends credits.
    if (not force and cache.get("sig") == sig
            and time.time() - cache.get("fetched", 0) < 3 * 3600):
        if "game_lines" not in cache and key:  # cache from before game lines existed: top up for 2 credits
            cache["game_lines"], rem = fetch_game_lines(key)
            cache["remaining"] = rem or cache.get("remaining")
            save_json(ODDS_CACHE_PATH, cache)
        return cache
    if not key:
        raise RuntimeError("No Odds API key set. Add one in Settings.")
    q = urllib.parse.urlencode({"apiKey": key})
    events, hdr = http_get(f"{ODDS_BASE}/events?{q}")
    now = datetime.now(timezone.utc)
    horizon = now + timedelta(hours=cfg["hours_ahead"])
    events = [e for e in events if now - timedelta(minutes=5) < parse_time(e["commence_time"]) < horizon]
    remaining = hdr.get("x-requests-remaining") or hdr.get("X-Requests-Remaining")
    game_lines, rem = fetch_game_lines(key)
    remaining = rem or remaining

    regions = "us,us_dfs" if cfg["include_dfs"] else "us"
    out_events = []
    for e in events:
        params = urllib.parse.urlencode({
            "apiKey": key, "regions": regions, "markets": ",".join(cfg["markets"]),
            "oddsFormat": "american",
        })
        try:
            d, h = http_get(f"{ODDS_BASE}/events/{e['id']}/odds?{params}")
            remaining = h.get("x-requests-remaining") or h.get("X-Requests-Remaining") or remaining
        except urllib.error.HTTPError as err:
            if err.code == 422 and cfg["include_dfs"]:
                params = params.replace("us%2Cus_dfs", "us")
                d, h = http_get(f"{ODDS_BASE}/events/{e['id']}/odds?{params}")
                remaining = h.get("x-requests-remaining") or remaining
            else:
                raise
        out_events.append(d)
    cache = {"sig": sig, "fetched": time.time(), "events": out_events, "remaining": remaining,
             "game_lines": game_lines}
    save_json(ODDS_CACHE_PATH, cache)
    return cache


def props_from_events(events):
    """Group outcomes into props: (event, player, market) with consensus book line."""
    props = {}
    for ev in events:
        for bk in ev.get("bookmakers", []):
            bkey = bk.get("key", "")
            for mk in bk.get("markets", []):
                if mk.get("key") not in MARKETS:
                    continue
                by_player = {}
                for o in mk.get("outcomes", []):
                    if o.get("point") is None or not o.get("description"):
                        continue
                    by_player.setdefault((o["description"], o["point"]), {})[o["name"]] = o.get("price")
                for (player, point), sides in by_player.items():
                    pid = f"{ev['id']}|{player}|{mk['key']}"
                    p = props.setdefault(pid, {
                        "event_id": ev["id"], "player": player, "market": mk["key"],
                        "label": MARKETS[mk["key"]][0],
                        "game": f"{ev.get('away_team')} @ {ev.get('home_team')}",
                        "home_team": ev.get("home_team"), "away_team": ev.get("away_team"),
                        "commence": ev.get("commence_time"),
                        "books": [], "dfs": [],
                    })
                    entry = {"book": bk.get("title", bkey), "key": bkey, "line": point,
                             "over": sides.get("Over"), "under": sides.get("Under")}
                    (p["dfs"] if is_dfs(bkey) else p["books"]).append(entry)
    result = []
    for p in props.values():
        if not p["books"]:
            continue
        lines = {}
        for b in p["books"]:
            lines[b["line"]] = lines.get(b["line"], 0) + 1
        consensus = sorted(lines.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        fair = []
        for b in p["books"]:
            if b["line"] == consensus and b["over"] is not None and b["under"] is not None:
                po, pu = american_to_prob(b["over"]), american_to_prob(b["under"])
                fair.append(po / (po + pu))
        p["book_line"] = consensus
        p["market_over"] = round(sum(fair) / len(fair), 4) if fair else None
        p["n_books"] = len(fair)
        pp = sorted([d for d in p["dfs"] if "prizepicks" in d["key"]], key=lambda d: abs(d["line"] - consensus))
        p["pp_line"] = pp[0]["line"] if pp else None
        p["pp_alt_lines"] = sorted({d["line"] for d in pp})
        result.append(p)
    return result


def update_line_history(rows):
    hist = load_json(HISTORY_PATH, {})
    now = time.time()
    hist = {k: v for k, v in hist.items() if now - v.get("first_seen", now) < 4 * 86400}
    for r in rows:
        k = f"{r['event_id']}|{r['player']}|{r['market']}"
        if k not in hist:
            hist[k] = {"first_seen": now, "line": r["book_line"], "over": r["market_over"]}
        r["opened_line"] = hist[k]["line"]
        r["opened_over"] = hist[k]["over"]
    save_json(HISTORY_PATH, hist)


def record_closing_lines(rows):
    """For tracked picks whose game hasn't started, keep the latest book price (for closing line value)."""
    picks = load_json(PICKS_PATH, [])
    now = datetime.now(timezone.utc)
    idx = {f"{r['event_id']}|{r['player']}|{r['market']}": r for r in rows}
    changed = False
    for pk in picks:
        if pk.get("result") or not pk.get("event_id"):
            continue
        if parse_time(pk["commence"]) <= now:
            continue
        r = idx.get(f"{pk['event_id']}|{pk['player']}|{pk['market']}")
        if r and r.get("market_over") is not None:
            pk["close_line"], pk["close_over"] = r["book_line"], r["market_over"]
            pk["close_at"] = now.isoformat()
            changed = True
    if changed:
        save_json(PICKS_PATH, picks)


def build_board(force=False):
    cfg = get_config()
    cache = fetch_odds(cfg, force=force)
    props = props_from_events(cache["events"])
    game_lines = cache.get("game_lines", {})
    players = sorted({p["player"] for p in props})

    def work(name):
        try:
            eid = espn_id_for(name)
            return name, eid, (gamelog(eid) if eid else None), None
        except Exception as ex:
            return name, None, None, str(ex)

    logs, errors = {}, []
    with ThreadPoolExecutor(max_workers=8) as pool:
        f_inj = pool.submit(_safe, injuries, default={})
        f_ts = pool.submit(_safe, team_stats, default={})
        for name, eid, log, err in pool.map(work, players):
            logs[name] = (eid, log)
            if err or not eid:
                errors.append(f"{name}: {err or 'not found on ESPN'}")
        inj = f_inj.result() or {}
        ts = f_ts.result() or {}
    if not inj:
        errors.append("ESPN injury report unavailable — injury adjustments skipped")
    if not ts:
        errors.append("ESPN team stats unavailable — matchup adjustments skipped")

    # teams playing tonight -> their OUT players' logs (for usage shifts)
    team_ids_tonight = {log["current"][0]["team_id"] for _, log in logs.values() if log and log["current"]}
    out_players = {aid: v for aid, v in inj.items() if v["status"] == "Out" and v["team_id"] in team_ids_tonight}
    out_logs = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for aid, log in zip(out_players, pool.map(lambda a: _safe(gamelog, a), out_players)):
            if log:
                out_logs[aid] = log

    by_key = ts.get("by_key", {})
    rows, ruled_out = [], set()
    for p in props:
        eid, log = logs.get(p["player"], (None, None))
        if not log:
            continue
        team_id = log["current"][0]["team_id"] if log["current"] else None
        home_id, away_id = by_key.get(team_key(p["home_team"])), by_key.get(team_key(p["away_team"]))
        home = (team_id == home_id) if team_id and home_id else None
        opp_id = (away_id if home else home_id) if home is not None else None
        gl = game_lines.get(p["event_id"], {})
        team_spread = implied = None
        if gl.get("home_spread") is not None and home is not None:
            team_spread = gl["home_spread"] if home else -gl["home_spread"]
            if gl.get("total"):
                implied = gl["total"] / 2 - team_spread / 2
        mates = [{"name": v["name"], "log": out_logs[aid]} for aid, v in out_players.items()
                 if v["team_id"] == team_id and aid != eid and aid in out_logs]
        ctx = {"espn_id": eid, "home": home, "opp_id": opp_id, "team_spread": team_spread,
               "implied_team_total": implied, "commence": p["commence"], "injuries": inj,
               "team_stats": ts, "teammates_out": mates}
        m = build_model(log, p["market"], ctx)
        if not m:
            continue
        own = inj.get(eid)
        if own and own["status"] == "Out":
            ruled_out.add(p["player"])
            continue
        p["espn_id"] = eid
        p["model"] = m
        p["injury_status"] = own["status"] if own else None
        p["game_total"] = gl.get("total")
        p["team_spread"] = team_spread
        p.pop("dfs", None)
        rows.append(p)
    update_line_history(rows)
    record_closing_lines(rows)
    return {
        "rows": rows,
        "fetched": cache.get("fetched"),
        "remaining": cache.get("remaining"),
        "errors": errors,
        "ruled_out": sorted(ruled_out),
        "has_pp": any(r.get("pp_line") is not None for r in rows),
        "has_game_lines": bool(game_lines),
    }


# ---------------------------------------------------------------- tracker
def settle_picks():
    picks = load_json(PICKS_PATH, [])
    now = datetime.now(timezone.utc)
    changed = False
    for pk in picks:
        if pk.get("result"):
            continue
        start = parse_time(pk["commence"])
        if now < start + timedelta(hours=3, minutes=30):
            continue
        try:
            log = gamelog(pk["espn_id"], max_age=900)
        except Exception:
            continue
        game = None
        for g in log["current"]:
            if abs((parse_time(g["date"]) - start).total_seconds()) < 12 * 3600:
                game = g
                break
        if game is None:
            if now > start + timedelta(hours=36):
                pk["result"], pk["actual"] = "void", None  # likely DNP — PrizePicks usually voids/reverts
                changed = True
            continue
        actual = sum(game[part] for part in MARKETS[pk["market"]][1])
        line = float(pk["line"])
        if actual == line:
            res = "push"
        elif (actual > line) == (pk["side"] == "over"):
            res = "win"
        else:
            res = "loss"
        pk["actual"], pk["result"] = actual, res
        changed = True
    if changed:
        save_json(PICKS_PATH, picks)
    return picks


def add_pick(body):
    need = ("player", "espn_id", "market", "side", "line", "p", "commence", "game")
    if any(k not in body for k in need) or body["side"] not in ("over", "under") or body["market"] not in MARKETS:
        raise ValueError("bad pick")
    picks = load_json(PICKS_PATH, [])
    pick = {k: body[k] for k in need}
    pick.update({"id": f"{int(time.time()*1000)}", "added": datetime.now(timezone.utc).isoformat(),
                 "label": MARKETS[body["market"]][0], "result": None, "actual": None,
                 "breakeven": body.get("breakeven"), "event_id": body.get("event_id"),
                 "book_line": body.get("book_line"), "book_over": body.get("book_over")})
    picks.append(pick)
    save_json(PICKS_PATH, picks)
    return pick


def delete_pick(pid):
    picks = [p for p in load_json(PICKS_PATH, []) if p.get("id") != pid]
    save_json(PICKS_PATH, picks)


# ---------------------------------------------------------------- demo
def demo_board():
    """Real ESPN stats + injuries + team context, made-up prop lines. Lets you see the app work before you have a key."""
    names = ["Nikola Jokic", "Luka Doncic", "Shai Gilgeous-Alexander", "Jayson Tatum", "Anthony Edwards",
             "Victor Wembanyama", "Jalen Brunson", "Tyrese Haliburton", "Domantas Sabonis", "Devin Booker"]
    rows, errors, ruled_out = [], [], []
    inj = _safe(injuries, default={}) or {}
    ts = _safe(team_stats, default={}) or {}
    commence = (datetime.now(timezone.utc) + timedelta(hours=6)).isoformat()
    teams = list((ts.get("teams") or {}).values())
    for i, name in enumerate(names):
        try:
            eid = espn_id_for(name)
            log = gamelog(eid) if eid else None
        except Exception as ex:
            errors.append(f"{name}: {ex}")
            continue
        if not log or not log["current"]:
            errors.append(f"{name}: no games this season")
            continue
        if (inj.get(eid) or {}).get("status") == "Out":
            ruled_out.append(name)
            continue
        team_id = log["current"][0]["team_id"]
        opp = next((t for t in teams[i % max(len(teams), 1):] + teams if t["id"] != team_id), None)
        mates = []
        for aid, v in inj.items():
            if v["status"] == "Out" and v["team_id"] == team_id and aid != eid:
                tl = _safe(gamelog, aid)
                if tl:
                    mates.append({"name": v["name"], "log": tl})
        ctx = {"espn_id": eid, "home": i % 2 == 0, "opp_id": opp["id"] if opp else None, "team_spread": None,
               "implied_team_total": None, "commence": commence, "injuries": inj, "team_stats": ts,
               "teammates_out": mates}
        for mk in DEFAULT_CONFIG["markets"]:
            m = build_model(log, mk, ctx)
            if not m:
                continue
            jitter = (sum(map(ord, name + mk)) % 7 - 3) / 40.0  # deterministic, unlike hash()
            line = math.floor(m["mu_base"] * (1.0 + jitter)) + 0.5
            own = inj.get(eid)
            rows.append({
                "event_id": f"demo{i}", "player": name, "market": mk, "label": MARKETS[mk][0],
                "game": f"DEMO vs {opp['name'] if opp else '?'} — not a real line", "commence": commence,
                "books": [], "book_line": line, "market_over": None, "n_books": 0, "pp_line": None,
                "espn_id": eid, "model": m, "injury_status": own["status"] if own else None,
                "opened_line": line, "opened_over": None,
            })
    return {"rows": rows, "fetched": time.time(), "remaining": None, "errors": errors, "ruled_out": ruled_out,
            "has_pp": False, "demo": True, "has_game_lines": False}


# ---------------------------------------------------------------- server
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj=None, raw=None, ctype="application/json"):
        body = raw if raw is not None else json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def _authorized(self):
        """When APP_PASSWORD is set (on a host), require it via the browser's built-in login prompt."""
        pw = os.environ.get("APP_PASSWORD")
        if not pw:
            return True
        import base64
        import hmac
        hdr = self.headers.get("Authorization", "")
        if hdr.startswith("Basic "):
            try:
                _, _, given = base64.b64decode(hdr[6:]).decode("utf-8").partition(":")
                if hmac.compare_digest(given, pw):
                    return True
            except ValueError:
                pass
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="NBA Prop Edge"')
        self.send_header("Content-Length", "0")
        self.end_headers()
        return False

    def do_GET(self):
        if not self._authorized():
            return
        u = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(u.query)
        try:
            if u.path in ("/", "/index.html"):
                with open(os.path.join(HERE, "index.html"), "rb") as f:
                    return self._send(200, raw=f.read(), ctype="text/html; charset=utf-8")
            if u.path == "/api/board":
                if qs.get("demo"):
                    return self._send(200, demo_board())
                return self._send(200, build_board(force=bool(qs.get("force"))))
            if u.path == "/api/picks":
                return self._send(200, settle_picks())
            if u.path == "/api/backtest":
                import backtest
                return self._send(200, backtest.status())
            if u.path == "/api/config":
                cfg = get_config()
                return self._send(200, {"has_key": bool(cfg["api_key"]), "markets": cfg["markets"],
                                        "include_dfs": cfg["include_dfs"], "hours_ahead": cfg["hours_ahead"],
                                        "all_markets": {k: v[0] for k, v in MARKETS.items()}})
            self._send(404, {"error": "not found"})
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8", "ignore")[:300]
            self._send(502, {"error": f"Upstream HTTP {e.code}: {msg}"})
        except Exception as e:
            self._send(500, {"error": str(e)})

    def do_POST(self):
        if not self._authorized():
            return
        u = urllib.parse.urlparse(self.path)
        try:
            body = self._body()
            if u.path == "/api/config":
                cfg = load_json(CONFIG_PATH, {})
                if "api_key" in body and body["api_key"].strip():
                    cfg["api_key"] = body["api_key"].strip()
                if "markets" in body:
                    cfg["markets"] = [m for m in body["markets"] if m in MARKETS] or DEFAULT_CONFIG["markets"]
                if "include_dfs" in body:
                    cfg["include_dfs"] = bool(body["include_dfs"])
                if "hours_ahead" in body:
                    cfg["hours_ahead"] = max(1, min(96, int(body["hours_ahead"])))
                save_json(CONFIG_PATH, cfg)
                return self._send(200, {"ok": True})
            if u.path == "/api/picks":
                return self._send(200, add_pick(body))
            if u.path == "/api/backtest/run":
                import backtest
                return self._send(200, {"started": backtest.start()})
            if u.path == "/api/picks/delete":
                delete_pick(body.get("id"))
                return self._send(200, {"ok": True})
            self._send(404, {"error": "not found"})
        except Exception as e:
            self._send(400, {"error": str(e)})


def main():
    # Locally: 127.0.0.1:8765 (only this computer). On a host that sets PORT: listen on all interfaces.
    hosted = bool(os.environ.get("PORT"))
    port = int(os.environ.get("PORT", PORT))
    host = "0.0.0.0" if hosted else "127.0.0.1"
    if hosted and not os.environ.get("APP_PASSWORD"):
        print("WARNING: APP_PASSWORD is not set, so anyone with the URL can use this app and your API credits.")
    srv = ThreadingHTTPServer((host, port), Handler)
    url = f"http://127.0.0.1:{port}/"
    print(f"NBA Prop Edge running on {host}:{port}  (Ctrl+C to stop)")
    if not hosted and "--no-browser" not in sys.argv:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
