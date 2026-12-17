"""Add expected goals (xG) from FootyStats to the match table.

Reads the FootyStats "Matches" CSVs in data/raw/footystats/ (one file per
season, any file name), matches every row to data/processed/matches.csv by
season, home team and away team, checks that the goals and the date agree, and
writes data/private/matches_xg.csv: matches.csv plus home_xg and away_xg.

The FootyStats files are licensed, so both the input folder and the output
file stay on this computer: .gitignore excludes data/raw/footystats/ and
data/private/. src/dixon_coles.py reads data/private/matches_xg.csv when it
exists, and then runs the goals + xG version.

Usage:
    python src/merge_xg.py                                # FootyStats files
    python src/merge_xg.py --folder data/raw/apifootball  # files from src/fetch_apifootball.py
"""

import argparse
import sys
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FOOTYSTATS_DIR = ROOT / "data" / "raw" / "footystats"
MATCHES = ROOT / "data" / "processed" / "matches.csv"
OUT = ROOT / "data" / "private" / "matches_xg.csv"

MAX_DATE_GAP_DAYS = 2   # time-zone and late-night kick-offs can shift the date by one day

# FootyStats name (after fold()) -> Football-Data name used in matches.csv.
# Names that fold to the same text as the Football-Data name need no entry.
TEAM_ALIASES = {
    "adana demirspor": "Ad. Demirspor",
    "istanbul basaksehir": "Buyuksehyr",
    "basaksehir": "Buyuksehyr",
    "istanbul basaksehir fk": "Buyuksehyr",
    "rams basaksehir": "Buyuksehyr",
    "goztepe": "Goztep",
    "gaziantep fk": "Gaziantep",
    "mke ankaragucu": "Ankaragucu",
    "caykur rizespor": "Rizespor",
    "fatih karagumruk": "Karagumruk",
    "bodrum fk": "Bodrumspor",
    "bodrum": "Bodrumspor",
}

# Our column -> possible FootyStats column names (first one found is used)
SOURCE_COLUMNS = {
    "fs_home": ["home_team_name", "team_a_name"],
    "fs_away": ["away_team_name", "team_b_name"],
    "fs_home_goals": ["home_team_goal_count", "team_a_goal_count"],
    "fs_away_goals": ["away_team_goal_count", "team_b_goal_count"],
    "home_xg": ["team_a_xg"],
    "away_xg": ["team_b_xg"],
}


def fold(name):
    """Lower case ASCII text: 'Beşiktaş JK' -> 'besiktas jk'."""
    name = str(name).replace("ı", "i").replace("İ", "I")
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return " ".join(name.lower().replace(".", " ").split())


def team_name(fs_name, known):
    """Map a FootyStats team name to the matches.csv name, or None if unknown."""
    key = fold(fs_name)
    if key in TEAM_ALIASES:
        return TEAM_ALIASES[key]
    by_fold = {fold(k): k for k in known}
    for candidate in (key, key.removesuffix(" fk"), key.removesuffix(" sk"), key.removesuffix(" jk"),
                      key.removesuffix(" as")):
        if candidate in by_fold:
            return by_fold[candidate]
    return None


def season_of(date):
    """A date in July or later belongs to the season that starts that year: 2021-08-13 -> '2021/22'."""
    start = date.year if date.month >= 7 else date.year - 1
    return f"{start}/{(start + 1) % 100:02d}"


def match_date(fs):
    """Kick-off date in Turkish time (UTC+3), from the Unix timestamp or else date_GMT."""
    if "timestamp" in fs.columns:
        ts = pd.to_datetime(pd.to_numeric(fs["timestamp"], errors="coerce"), unit="s", utc=True)
    else:
        ts = pd.to_datetime(fs["date_GMT"], format="%b %d %Y - %I:%M%p", utc=True)
    return ts.dt.tz_convert("Europe/Istanbul").dt.tz_localize(None).dt.normalize()


def read_footystats(folder):
    """All FootyStats match files in the folder as one table with our column names."""
    files = sorted(folder.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files in {folder}. Get the xG files first "
                                "(see README, section 'xG data').")
    tables = []
    for path in files:
        raw = pd.read_csv(path)
        if "status" in raw.columns:                      # drop postponed or cancelled fixtures
            raw = raw[raw["status"].astype(str).str.lower() == "complete"]
        table = pd.DataFrame({"date": match_date(raw), "source_file": path.name})
        for ours, options in SOURCE_COLUMNS.items():
            found = next((c for c in options if c in raw.columns), None)
            if found is None:
                raise KeyError(f"{path.name} has none of the columns {options}; is it a Matches CSV?")
            table[ours] = raw[found].to_numpy()
        tables.append(table)
    fs = pd.concat(tables, ignore_index=True)
    for col in ["fs_home_goals", "fs_away_goals", "home_xg", "away_xg"]:
        fs[col] = pd.to_numeric(fs[col], errors="coerce")
    # FootyStats writes 0 or -1 when it has no xG for a match
    no_xg = (fs.home_xg < 0) | (fs.away_xg < 0) | ((fs.home_xg == 0) & (fs.away_xg == 0))
    fs.loc[no_xg, ["home_xg", "away_xg"]] = float("nan")
    fs["season"] = fs["date"].map(season_of)
    return fs


def merge_xg(matches, fs):
    """Add home_xg/away_xg to matches. Returns (merged table, report dict)."""
    known = set(matches.home) | set(matches.away)
    fs = fs.copy()
    fs["home"] = fs.fs_home.map(lambda n: team_name(n, known))
    fs["away"] = fs.fs_away.map(lambda n: team_name(n, known))
    unknown = sorted(set(fs.loc[fs.home.isna(), "fs_home"]) | set(fs.loc[fs.away.isna(), "fs_away"]))
    fs = fs.dropna(subset=["home", "away"])

    dupes = fs.duplicated(["season", "home", "away"], keep=False)
    if dupes.any():
        raise ValueError("FootyStats has the same home/away pair twice in a season:\n"
                         + fs.loc[dupes, ["season", "date", "home", "away"]].head(20).to_string())

    keep = ["season", "home", "away", "date", "fs_home_goals", "fs_away_goals", "home_xg", "away_xg"]
    m = matches.drop(columns=["home_xg", "away_xg"], errors="ignore")
    merged = m.merge(fs[keep].rename(columns={"date": "fs_date"}), on=["season", "home", "away"],
                     how="left", validate="one_to_one", indicator=True)
    found = merged["_merge"] == "both"
    gap = (merged.date - merged.fs_date).dt.days.abs()
    bad_date = found & (gap > MAX_DATE_GAP_DAYS)
    bad_goals = found & ((merged.home_goals != merged.fs_home_goals) | (merged.away_goals != merged.fs_away_goals))
    bad = bad_date | bad_goals
    # a row that disagrees on the date or the score is not trusted: no xG for it
    merged.loc[bad, ["home_xg", "away_xg"]] = float("nan")

    report = {
        "unknown_teams": unknown,
        "not_in_footystats": merged.loc[~found, ["season", "date", "home", "away"]],
        "date_mismatch": merged.loc[bad_date, ["season", "date", "fs_date", "home", "away"]],
        "score_mismatch": merged.loc[bad_goals, ["season", "date", "home", "away", "home_goals",
                                                 "away_goals", "fs_home_goals", "fs_away_goals"]],
        "footystats_unused": len(fs) - int(found.sum()),
    }
    merged = merged.drop(columns=["fs_date", "fs_home_goals", "fs_away_goals", "_merge"])
    return merged, report


def print_report(merged, report):
    print("xG coverage per season (matches with xG / matches):")
    cover = merged.groupby("season").agg(matches=("match_id", "size"), with_xg=("home_xg", "count"))
    print(cover.to_string(), "\n")
    if report["unknown_teams"]:
        print("Team names not recognised (add them to TEAM_ALIASES in src/merge_xg.py):")
        for name in report["unknown_teams"]:
            print(f"  {name!r}  (folded: {fold(name)!r})")
        print()
    for key, title in [("not_in_footystats", "Matches with no FootyStats row"),
                       ("date_mismatch", f"Dates more than {MAX_DATE_GAP_DAYS} days apart (xG left empty)"),
                       ("score_mismatch", "Scores that differ (xG left empty)")]:
        table = report[key]
        if len(table):
            print(f"{title}: {len(table)}")
            print(table.head(20).to_string(index=False), "\n")
    print(f"FootyStats rows not used (e.g. awarded or removed matches): {report['footystats_unused']}")


def main():
    parser = argparse.ArgumentParser(description="Join per-match xG onto matches.csv")
    parser.add_argument("--folder", type=Path, default=FOOTYSTATS_DIR,
                        help="folder with the xG CSVs (default: data/raw/footystats)")
    folder = parser.parse_args().folder
    matches = pd.read_csv(MATCHES, parse_dates=["date"])
    fs = read_footystats(folder if folder.is_absolute() else ROOT / folder)
    merged, report = merge_xg(matches, fs)
    print_report(merged, report)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    merged.assign(date=merged.date.dt.strftime("%Y-%m-%d")).to_csv(OUT, index=False)
    print(f"\nWrote {OUT.relative_to(ROOT)} ({len(merged)} matches, "
          f"{merged.home_xg.notna().sum()} with xG). It stays local: data/private/ is git-ignored.")
    if report["unknown_teams"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
