"""Download per-match expected goals (xG) for the Süper Lig from API-Football.

API-Football (api-football.com) has a free plan: 100 requests a day, no card,
seasons 2022, 2023 and 2024 only (= 2022/23, 2023/24, 2024/25 in our labels).
Its match statistics include "expected_goals". Its terms forbid reselling or
sharing the raw data, so everything this script writes stays on this computer:
data/raw/apifootball/ is in .gitignore.

Setup: create a free account at https://dashboard.api-football.com, copy the API
key, and put this line in a file called .env in the repository folder
(.env is git-ignored):

    APIFOOTBALL_KEY=your-key-here

Usage:
    python src/fetch_apifootball.py --check     # about 8 requests: does each free season have xG?
    python src/fetch_apifootball.py             # download 2022-2024; safe to stop and run again
    python src/fetch_apifootball.py --seasons 2022 2023 2024 2025

Every answer is cached in data/raw/apifootball/cache/, so a rerun only asks for
what is still missing, and the daily limit is never wasted. When the cache is
complete the script writes data/raw/apifootball/apifootball_<season>.csv, which
src/merge_xg.py reads with:

    python src/merge_xg.py --folder data/raw/apifootball
"""

import argparse
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "raw" / "apifootball"
CACHE = OUT_DIR / "cache"
BASE_URL = "https://v3.football.api-sports.io"
LEAGUE = 203                       # Turkey, Süper Lig
FREE_SEASONS = [2022, 2023, 2024]  # what the free plan allows (December 2026)
PAUSE = 6.5                        # seconds between requests: the free plan allows 10 a minute
BATCH = 20                         # fixtures per /fixtures?ids= request (API maximum)
FINISHED = {"FT", "AET", "PEN"}    # played to the end; AWD/WO (awarded) are left out


class QuotaReached(Exception):
    pass


# ------------------------------------------------------------------ HTTP
def api_key():
    key = os.environ.get("APIFOOTBALL_KEY")
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("APIFOOTBALL_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        sys.exit("No API key: put APIFOOTBALL_KEY=... in .env (see the top of this file).")
    return key


def ssl_context():
    try:                     # uses the Windows / macOS certificate store, like pip's truststore option
        import truststore
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        return ssl.create_default_context()


class Client:
    """Tiny API-Football client: pauses between requests and stops at the daily limit."""

    def __init__(self, key, pause=PAUSE):
        self.key, self.pause, self.last, self.used = key, pause, 0.0, 0
        self.ctx = ssl_context()

    def get(self, endpoint, **params):
        wait = self.pause - (time.time() - self.last)
        if wait > 0:
            time.sleep(wait)
        url = f"{BASE_URL}/{endpoint}"
        if params:
            url += "?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers={"x-apisports-key": self.key})
        with urllib.request.urlopen(req, context=self.ctx, timeout=30) as resp:
            body = json.load(resp)
            remaining = resp.headers.get("x-ratelimit-requests-remaining")
        self.last = time.time()
        self.used += 1
        errors = body.get("errors") or {}
        if errors:
            text = json.dumps(errors)
            if "ratelimit" in text.lower():          # too fast: wait a minute and try again
                time.sleep(60)
                return self.get(endpoint, **params)
            if "request" in text.lower() and "limit" in text.lower():
                raise QuotaReached(text)
        if remaining is not None and int(remaining) <= 0:
            body["_quota_reached"] = True
        return body


# ------------------------------------------------------------------ parsing (pure functions, tested)
def fixture_rows(fixtures):
    """/fixtures response items -> one row per match (no xG yet)."""
    rows = []
    for f in fixtures:
        rows.append({
            "fixture_id": f["fixture"]["id"],
            "timestamp": f["fixture"]["timestamp"],
            "status_short": f["fixture"]["status"]["short"],
            "home_team_id": f["teams"]["home"]["id"],
            "home_team_name": f["teams"]["home"]["name"],
            "away_team_name": f["teams"]["away"]["name"],
            "home_team_goal_count": f["goals"]["home"],
            "away_team_goal_count": f["goals"]["away"],
        })
    return pd.DataFrame(rows)


def xg_from_statistics(stats, home_team_id):
    """Statistics list (two teams) -> (home xG, away xG); None where missing."""
    home = away = None
    for team in stats or []:
        value = next((s["value"] for s in team.get("statistics", []) if s["type"] == "expected_goals"), None)
        value = float(value) if value not in (None, "") else None
        if team["team"]["id"] == home_team_id:
            home = value
        else:
            away = value
    return home, away


def season_table(fixtures, stats_by_id):
    """Fixtures + cached statistics -> table in the column layout src/merge_xg.py reads."""
    t = fixture_rows(fixtures)
    if t.empty:
        return t
    xg = [xg_from_statistics(stats_by_id.get(i), h) for i, h in zip(t.fixture_id, t.home_team_id)]
    t["team_a_xg"] = [h for h, _ in xg]
    t["team_b_xg"] = [a for _, a in xg]
    t["status"] = t.status_short.map(lambda s: "complete" if s in FINISHED else s.lower())
    return t[["fixture_id", "timestamp", "status", "home_team_name", "away_team_name",
              "home_team_goal_count", "away_team_goal_count", "team_a_xg", "team_b_xg"]]


# ------------------------------------------------------------------ download with cache
def load_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def season_fixtures(client, season):
    path = CACHE / str(season) / "fixtures.json"
    cached = load_json(path)
    if cached is not None:
        return cached
    body = client.get("fixtures", league=LEAGUE, season=season)
    if body.get("errors"):
        raise RuntimeError(f"Season {season}: {body['errors']}")
    save_json(path, body["response"])
    return body["response"]


def download_statistics(client, season, fixtures):
    """Fetch statistics for every finished fixture not yet in the cache. Returns {id: statistics}."""
    folder = CACHE / str(season) / "statistics"
    finished = [f["fixture"]["id"] for f in fixtures if f["fixture"]["status"]["short"] in FINISHED]
    stats = {i: load_json(folder / f"{i}.json") for i in finished}
    todo = [i for i, s in stats.items() if s is None]
    print(f"  {season}: {len(finished)} finished matches, {len(todo)} still to download")
    use_batch = True
    while todo:
        chunk = todo[:BATCH] if use_batch else todo[:1]
        if use_batch:
            body = client.get("fixtures", ids="-".join(map(str, chunk)))
            items = {f["fixture"]["id"]: f.get("statistics") for f in body.get("response", [])}
            if body.get("errors") or not any(items.values()):
                print("  batch requests give no statistics on this plan: switching to one request per match")
                use_batch = False
                continue
        else:
            body = client.get("fixtures/statistics", fixture=chunk[0])
            if body.get("errors"):
                raise RuntimeError(f"Fixture {chunk[0]}: {body['errors']}")
            items = {chunk[0]: body.get("response", [])}
        for i in chunk:
            stats[i] = items.get(i) or []
            save_json(folder / f"{i}.json", stats[i])
        todo = todo[len(chunk):]
        if body.get("_quota_reached"):
            raise QuotaReached("daily limit used up")
    return stats


def check(client, seasons=FREE_SEASONS):
    """Spend about 8 requests to see whether Süper Lig matches have xG in each free season.

    For every season it asks for statistics of the last two finished matches and prints
    which statistic types come back, so "no statistics at all" and "statistics but
    no expected_goals" can be told apart.
    """
    status = client.get("status")
    acct = status.get("response") or {}
    if isinstance(acct, dict) and acct.get("requests"):
        print(f"Plan: {acct.get('subscription', {}).get('plan')}, requests today: "
              f"{acct['requests'].get('current')} of {acct['requests'].get('limit_day')}")
    for season in seasons:
        fixtures = season_fixtures(client, season)
        done = [f for f in fixtures if f["fixture"]["status"]["short"] in FINISHED]
        print(f"\nSeason {season}: {len(fixtures)} fixtures, {len(done)} finished")
        for f in done[-2:]:                              # late-season matches
            body = client.get("fixtures/statistics", fixture=f["fixture"]["id"])
            stats = body.get("response") or []
            types = sorted({s["type"] for team in stats for s in team.get("statistics", [])})
            h, a = xg_from_statistics(stats, f["teams"]["home"]["id"])
            print(f"  {f['teams']['home']['name']} - {f['teams']['away']['name']} "
                  f"{f['goals']['home']}-{f['goals']['away']}: xG {h} - {a}")
            print(f"    statistic types returned: {', '.join(types) if types else 'none'}")
            if body.get("errors"):
                print(f"    errors: {body['errors']}")
    print(f"\nUsed {client.used} requests.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="only test access and xG coverage")
    parser.add_argument("--seasons", nargs="+", type=int, default=FREE_SEASONS)
    args = parser.parse_args()
    client = Client(api_key())
    if args.check:
        check(client)
        return
    complete = True
    try:
        for season in args.seasons:
            fixtures = season_fixtures(client, season)
            stats = download_statistics(client, season, fixtures)
            table = season_table(fixtures, stats)
            path = OUT_DIR / f"apifootball_{season}.csv"
            table.to_csv(path, index=False)
            print(f"  wrote {path.relative_to(ROOT)}: {table.team_a_xg.notna().sum()} of "
                  f"{(table.status == 'complete').sum()} finished matches have xG")
    except QuotaReached as e:
        complete = False
        print(f"\nStopped: the daily request limit is reached ({e}). Run the script again tomorrow; "
              "it continues where it stopped.")
    print(f"Used {client.used} requests this run.")
    if complete:
        print("All seasons done. Next: python src/merge_xg.py --folder data/raw/apifootball")


if __name__ == "__main__":
    main()
