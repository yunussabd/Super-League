# Week 9: Exploring the data (draft for the report)

Draft paragraphs for the report, written from the output of `python src/explore.py`
(tables in `results/explore/`, charts in `results/figures/explore_*.png`). Edit freely.
All numbers cover the five seasons 2021/22–2025/26 (1,692 matches). The 2025/26 test
season is only described here; nothing in this step is used to choose or tune a model.

## Draft paragraphs

**Data quality.** The cleaned match table has 1,692 matches and 25 columns. Only three
columns contain missing values: the Bet365 closing odds (`b365c_h`, `b365c_d`, `b365c_a`)
are empty for every match because they are empty in the copy of the Football-Data files
used, so the analysis uses the opening odds. All other columns, including goals, shots,
shots on target and the opening odds, are complete, and eleven consistency checks pass
(no duplicate matches, results agree with the goals, shots on target never exceed shots,
odds above 1.0, fair probabilities sum to 1). Compared with a full double round robin,
three seasons have fewer matches: in 2022/23, Hatayspor and Gaziantep withdrew after the
February 2023 earthquake and their 29 remaining matches were awarded 3–0, so they were
removed; in 2023/24, one abandoned and awarded match (İstanbulspor–Trabzonspor) was
removed; and 28 matches of 2024/25 are missing from the season file.

**Goals, shots and results.** Home teams scored 1.59 goals per match on average
(SD 1.29) and away teams 1.25 (SD 1.18); a match had 2.84 goals on average (SD 1.71,
median 3, mode 2). Goal counts are skewed to the right: most matches end with few goals
and a small number end with many (maximum 9). The most common final score was 1–1
(12.4% of matches), followed by 2–1 (9.8%) and 1–0 (9.0%). Home teams won 45.6% of
matches, 25.4% were draws and 29.0% were away wins, and home teams also had more shots
(13.9 vs 11.4) and more shots on target (4.95 vs 3.98) per match. A team's shots on
target are more closely related to its goals (correlation 0.57 for home teams, 0.59 for
away teams) than its total shots are (0.27 and 0.29). The season averages are similar
across the five seasons; 2022/23 had the most goals per match (3.05) and 2025/26 the
fewest (2.65).

**Bookmaker odds.** After removing the margin, the Bet365 odds give a home win an
average probability of 0.44 (SD 0.15), a draw 0.25 (SD 0.04) and an away win 0.31
(SD 0.14). The draw probability varies much less than the other two: it stays between
0.07 and 0.44 and is close to 0.25–0.30 for most matches. The decimal odds themselves are
strongly skewed to the right (skewness about 3) because of a few heavy underdogs, which
is one reason the analysis works with probabilities rather than raw odds. The outcomes
follow the odds: when the home-win probability was below 0.30 the home team won 14% of
matches, and when it was 0.60 or higher it won 76%. The bookmaker margin averaged 6.55%
and was stable from 2021/22 to 2024/25 (6.1–6.4%), but higher and more variable in
2025/26 (8.0%, SD 1.06).

## Where each number comes from

| Paragraph | Table or chart |
| --- | --- |
| Data quality | `results/explore/missing_values.csv`, `results/explore/schedule_gaps.csv`, `results/data_checks.txt` (consistency checks) |
| Goals, shots and results | `results/explore/statistics_all_seasons.csv`, `season_means.csv`, `result_counts.csv`, `top_scorelines.csv`, `correlations.csv`; charts `explore_goals_home_away.png`, `explore_scorelines.png`, `explore_shots_by_season.png`, `explore_sot_vs_goals.png` |
| Bookmaker odds | `results/explore/statistics_all_seasons.csv`, `season_means.csv`; charts `explore_implied_probabilities.png`, `explore_results_by_favourite.png`, `margin_by_season.png` |

Note on the mode: for counts (goals, shots) the mode is the most frequent value. Odds,
probabilities and the margin almost never repeat exactly, so their mode is taken after
rounding to two decimals.
