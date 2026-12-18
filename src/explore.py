"""
Week 9 - exploring the data from different angles (tables and plots).

Answers three questions about data/processed/matches.csv:

    1. Is the data clean?      missing values per column, with the reason for each gap,
                               and matches missing from each season's schedule
    2. What do the variables   mean, standard deviation, median, mode, min, max and skewness
       look like?              for goals, shots, shots on target, odds, implied probabilities
                               and the bookmaker margin, for all matches and per season
    3. How do they relate?     result and scoreline frequencies, correlations, and six charts

2025/26 (the locked test season) is included in the descriptive tables only,
as a description of the data. Nothing here is used to choose or tune a model.

Run from the repository folder:

    python src/explore.py

Output:
    results/explore/*.csv          the tables printed below
    results/figures/explore_*.png  the charts
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save charts to files, no pop-up windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "matches.csv"
OUT = ROOT / "results" / "explore"
FIG = ROOT / "results" / "figures"

# Colours already used by descriptive.py, so all report charts match.
HOME, DRAW, AWAY = "#2a6f97", "#a9a9a9", "#c8553d"

# Variables described in the statistics tables (name in table -> description).
VARIABLES = {
    "home_goals": "goals scored by the home team",
    "away_goals": "goals scored by the away team",
    "total_goals": "goals in the match",
    "goal_diff": "home goals minus away goals",
    "home_shots": "shots by the home team",
    "away_shots": "shots by the away team",
    "home_sot": "shots on target by the home team",
    "away_sot": "shots on target by the away team",
    "b365_h": "Bet365 decimal odds, home win",
    "b365_d": "Bet365 decimal odds, draw",
    "b365_a": "Bet365 decimal odds, away win",
    "p_home": "implied probability of a home win (margin removed)",
    "p_draw": "implied probability of a draw (margin removed)",
    "p_away": "implied probability of an away win (margin removed)",
    "margin_pct": "Bet365 margin in %",
}
# Count variables: the mode is the most frequent value. Continuous variables (odds,
# probabilities, margin) almost never repeat exactly, so their mode is taken after
# rounding to MODE_DECIMALS places.
COUNT_VARIABLES = ["home_goals", "away_goals", "total_goals", "goal_diff",
                   "home_shots", "away_shots", "home_sot", "away_sot"]
MODE_DECIMALS = 2

# Why a column can be empty. Used to explain each gap in the missing-values table.
MISSING_REASONS = {
    "b365c_h": "Bet365 closing odds: empty in the copy of the Football-Data files in data/raw/",
    "b365c_d": "same as b365c_h",
    "b365c_a": "same as b365c_h",
}

# Why a season has fewer matches than a full double round robin.
SCHEDULE_REASONS = {
    "2022/23": "Hatayspor and Gaziantep withdrew after the February 2023 earthquake; "
               "their 29 remaining matches were awarded 3-0 and are removed by load_data.py",
    "2023/24": "İstanbulspor–Trabzonspor (19 Dec 2023) was abandoned and awarded; removed",
    "2024/25": "28 matches missing from the copy of the season file in data/raw/",
}


# ------------------------------------------------------------------ preparation
def prepare(df):
    """Add the derived columns used below."""
    return df.assign(total_goals=df.home_goals + df.away_goals,
                     goal_diff=df.home_goals - df.away_goals,
                     margin_pct=df.margin * 100)


# ------------------------------------------------------------------ 1. cleanliness
def missing_table(df):
    """Missing values for every column, with the reason for each gap."""
    missing = df.isna().sum()
    table = pd.DataFrame({"missing": missing,
                          "percent": (missing / len(df) * 100).round(1)})
    table["reason"] = [MISSING_REASONS.get(c, "unexplained gap: check") if n else ""
                       for c, n in missing.items()]
    table.index.name = "column"
    return table


def schedule_table(df):
    """Matches per season against a full double round robin (every team plays
    every other team home and away)."""
    g = df.groupby("season")
    table = pd.DataFrame({"teams": g.home.nunique(), "matches": g.size()})
    table["full_schedule"] = table.teams * (table.teams - 1)
    table["missing"] = table.full_schedule - table.matches
    table["reason"] = [SCHEDULE_REASONS.get(s, "unexplained gap: check") if n else ""
                       for s, n in table.missing.items()]
    return table


# ------------------------------------------------------------------ 2. statistics
def mode(values, decimals=None):
    """Most frequent value (the smallest one if several are tied)."""
    v = values.dropna()
    if decimals is not None:
        v = v.round(decimals)
    m = v.mode()
    return m.iloc[0] if len(m) else np.nan


def stats_table(df, variables=VARIABLES):
    """n, mean, std, median, mode, min, max and skewness for each variable."""
    rows = {}
    for col in variables:
        v = df[col]
        rows[col] = {
            "n": int(v.count()),
            "mean": v.mean(),
            "std": v.std(),
            "median": v.median(),
            "mode": mode(v, None if col in COUNT_VARIABLES else MODE_DECIMALS),
            "min": v.min(),
            "max": v.max(),
            "skew": v.skew(),  # > 0: long tail to the right
        }
    table = pd.DataFrame(rows).T
    table["n"] = table.n.astype(int)
    table.index.name = "variable"
    return table


def stats_by_season(df, variables=VARIABLES):
    """Mean and standard deviation of each variable in each season (long table)."""
    rows = []
    for season, part in df.groupby("season"):
        t = stats_table(part, variables)
        for var, r in t.iterrows():
            rows.append({"season": season, "variable": var, "n": r.n, "mean": r["mean"],
                         "std": r["std"], "median": r["median"], "mode": r["mode"]})
    return pd.DataFrame(rows)


def season_means(by_season):
    """Wide view of stats_by_season: one row per variable, 'mean (std)' per season."""
    cell = by_season.assign(text=by_season["mean"].map("{:.2f}".format) + " ("
                            + by_season["std"].map("{:.2f}".format) + ")")
    return cell.pivot(index="variable", columns="season", values="text").reindex(
        [v for v in VARIABLES if v in set(by_season.variable)])


# ------------------------------------------------------------------ 3. frequencies and relations
def result_counts(df):
    """How often each result happens, per season and overall (counts and %)."""
    counts = pd.crosstab(df.season, df.result).reindex(columns=["H", "D", "A"], fill_value=0)
    counts.loc["all seasons"] = counts.sum()
    pct = counts.div(counts.sum(axis=1), axis=0) * 100
    counts.columns = ["home_wins", "draws", "away_wins"]
    pct.columns = ["home_win_%", "draw_%", "away_win_%"]
    return counts.join(pct.round(1))


def top_scorelines(df, n=10):
    """The n most common final scores."""
    score = df.home_goals.astype(str) + "-" + df.away_goals.astype(str)
    counts = score.value_counts()
    table = pd.DataFrame({"matches": counts, "percent": (counts / len(df) * 100).round(1)})
    table.index.name = "score"
    return table.head(n)


def correlations(df):
    """Pearson correlations between shots, shots on target, goals and the implied probability."""
    cols = ["home_shots", "home_sot", "home_goals", "away_shots", "away_sot", "away_goals", "p_home"]
    return df[cols].corr().round(2)


# ------------------------------------------------------------------ charts
def _save(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=150)
    plt.close()


def charts(df):
    FIG.mkdir(parents=True, exist_ok=True)
    seasons = sorted(df.season.unique())

    # 1. home and away goals side by side: is home advantage visible in the counts?
    goals = np.arange(0, int(max(df.home_goals.max(), df.away_goals.max())) + 1)
    home = df.home_goals.value_counts().reindex(goals, fill_value=0) / len(df) * 100
    away = df.away_goals.value_counts().reindex(goals, fill_value=0) / len(df) * 100
    plt.figure(figsize=(7, 4))
    plt.bar(goals - 0.2, home, width=0.38, color=HOME, label="Home team")
    plt.bar(goals + 0.2, away, width=0.38, color=AWAY, label="Away team")
    plt.xticks(goals)
    plt.xlabel("Goals scored in the match"); plt.ylabel("% of matches")
    plt.title("Goals scored by home and away teams, all seasons")
    plt.legend(frameon=False)
    _save("explore_goals_home_away.png")

    # 2. most common scorelines (heat map of home goals x away goals)
    grid = pd.crosstab(df.home_goals.clip(upper=5), df.away_goals.clip(upper=5))
    grid = grid.reindex(index=range(6), columns=range(6), fill_value=0) / len(df) * 100
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(grid.to_numpy(), cmap="Blues", origin="lower")
    for i in range(6):
        for j in range(6):
            val = grid.iat[i, j]
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if val > grid.to_numpy().max() * 0.6 else "black")
    labels = ["0", "1", "2", "3", "4", "5+"]
    ax.set_xticks(range(6), labels); ax.set_yticks(range(6), labels)
    ax.set_xlabel("Away goals"); ax.set_ylabel("Home goals")
    ax.set_title("Final scores, % of matches")
    fig.colorbar(im, ax=ax, shrink=0.8, label="% of matches")
    _save("explore_scorelines.png")

    # 3. shots and shots on target per match, by season (box plots: spread and outliers)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    for ax, col, title in [(axes[0], "shots", "Shots per match (both teams)"),
                           (axes[1], "sot", "Shots on target per match (both teams)")]:
        total = df[f"home_{col}"] + df[f"away_{col}"]
        ax.boxplot([total[df.season == s] for s in seasons], tick_labels=seasons)
        ax.set_title(title); ax.tick_params(axis="x", rotation=30)
    axes[0].set_ylabel("Count")
    _save("explore_shots_by_season.png")

    # 4. shots on target and goals: average goals for each number of shots on target
    rows = []
    for side, colour, label in [("home", HOME, "Home team"), ("away", AWAY, "Away team")]:
        g = df.groupby(df[f"{side}_sot"].clip(upper=12))[f"{side}_goals"].agg(["mean", "size"])
        g = g[g["size"] >= 10]  # skip values with too few matches
        rows.append((g, colour, label))
    plt.figure(figsize=(7, 4))
    for g, colour, label in rows:
        plt.plot(g.index, g["mean"], "o-", color=colour, label=label, linewidth=2, markersize=6)
    plt.xlabel("Shots on target by the team (12 = 12 or more)")
    plt.ylabel("Average goals scored")
    plt.title("Average goals by shots on target (values with 10+ matches)")
    plt.legend(frameon=False); plt.grid(alpha=0.3)
    _save("explore_sot_vs_goals.png")

    # 5. implied probabilities: how sure is the bookmaker about each outcome?
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    bins = np.arange(0, 1.0001, 0.05)
    for ax, col, colour, title in [(axes[0], "p_home", HOME, "Home win"),
                                   (axes[1], "p_draw", DRAW, "Draw"),
                                   (axes[2], "p_away", AWAY, "Away win")]:
        ax.hist(df[col], bins=bins, color=colour, edgecolor="white")
        ax.axvline(df[col].mean(), color="black", linestyle="--", linewidth=1)
        ax.set_title(f"{title} (mean {df[col].mean():.2f})")
        ax.set_xlabel("Implied probability")
    axes[0].set_ylabel("Matches")
    fig.suptitle("Bet365 implied probabilities (margin removed), all seasons")
    _save("explore_implied_probabilities.png")

    # 6. result shares by how strongly the bookmaker favoured the home team
    labels = ["< 0.30", "0.30-0.45", "0.45-0.60", "≥ 0.60"]
    band = pd.cut(df.p_home, [0, 0.30, 0.45, 0.60, 1.0], labels=labels, right=False)
    shares = pd.crosstab(band, df.result, normalize="index").reindex(columns=["H", "D", "A"]) * 100
    n = band.value_counts().reindex(labels)
    ax = shares.plot(kind="bar", stacked=True, color=[HOME, DRAW, AWAY], figsize=(7, 4), rot=0,
                     edgecolor="white", linewidth=1)
    ax.set_xticklabels([f"{lab}\n({n[lab]} matches)" for lab in labels])
    ax.set_xlabel("Bet365 home-win probability"); ax.set_ylabel("% of matches")
    ax.set_title("What happened, by the bookmaker's home-win probability")
    ax.legend(["Home win", "Draw", "Away win"], loc="upper left", bbox_to_anchor=(1.01, 1),
              frameon=False)
    _save("explore_results_by_favourite.png")


def main():
    df = prepare(pd.read_csv(DATA, parse_dates=["date"]))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)

    tables = {
        "missing_values": missing_table(df),
        "schedule_gaps": schedule_table(df),
        "statistics_all_seasons": stats_table(df).round(3),
        "statistics_by_season": stats_by_season(df).round(3),
        "season_means": season_means(stats_by_season(df)),
        "result_counts": result_counts(df),
        "top_scorelines": top_scorelines(df),
        "correlations": correlations(df),
    }
    for name, table in tables.items():
        table.to_csv(OUT / f"{name}.csv", index=name != "statistics_by_season")

    m = tables["missing_values"]
    print(f"1. Missing values ({len(df):,} matches, {df.shape[1]} columns)")
    print(m[m.missing > 0].to_string())
    print(f"The other {(m.missing == 0).sum()} columns have no missing values.\n")
    print("Matches per season against a full schedule")
    print(tables["schedule_gaps"].to_string(), "\n")
    print("2. Statistics, all seasons (mode of odds/probabilities after rounding to 2 decimals)")
    print(tables["statistics_all_seasons"].round(2).to_string(), "\n")
    print("Mean (std) per season")
    print(tables["season_means"].to_string(), "\n")
    print("3. Results")
    print(tables["result_counts"].to_string(), "\n")
    print("Most common scores")
    print(tables["top_scorelines"].to_string(), "\n")
    print("Correlations")
    print(tables["correlations"].to_string(), "\n")

    charts(df)
    print(f"Saved {len(tables)} tables in {OUT.relative_to(ROOT)} "
          f"and 6 charts as {FIG.relative_to(ROOT)}/explore_*.png")


if __name__ == "__main__":
    main()
