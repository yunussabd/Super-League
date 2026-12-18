"""
Tests for src/explore.py on a small made-up match table.

    python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import explore  # noqa: E402


def made_up_matches():
    """Two seasons; season A has 3 teams (full schedule = 6) but only 5 matches."""
    rows = [
        # season, home, away, hg, ag, result, hs, as, hsot, asot, odds h/d/a, closing odds
        ("A", "X", "Y", 2, 1, "H", 10, 5, 4, 2, 2.0, 3.5, 4.0),
        ("A", "Y", "X", 0, 0, "D", 8, 9, 3, 3, 2.5, 3.2, 3.0),
        ("A", "X", "Z", 1, 1, "D", 12, 7, 5, 2, 1.8, 3.6, 4.5),
        ("A", "Z", "X", 0, 3, "A", 6, 14, 1, 6, 3.5, 3.4, 2.1),
        ("A", "Y", "Z", 1, 0, "H", 11, 6, 4, 1, 2.2, 3.3, 3.4),
        ("B", "X", "Y", 1, 1, "D", 9, 9, 3, 3, 2.4, 3.3, 3.0),
        ("B", "Y", "X", 2, 0, "H", 13, 4, 6, 1, 2.1, 3.4, 3.6),
    ]
    df = pd.DataFrame(rows, columns=["season", "home", "away", "home_goals", "away_goals", "result",
                                     "home_shots", "away_shots", "home_sot", "away_sot",
                                     "b365_h", "b365_d", "b365_a"])
    inv = 1 / df[["b365_h", "b365_d", "b365_a"]]
    total = inv.sum(axis=1)
    df["p_home"], df["p_draw"], df["p_away"] = (inv.T / total).to_numpy()
    df["margin"] = total - 1
    df["b365c_h"] = np.nan
    return explore.prepare(df)


class TestExplore(unittest.TestCase):
    def setUp(self):
        self.df = made_up_matches()

    def test_prepare_adds_derived_columns(self):
        self.assertEqual(self.df.total_goals.tolist(), [3, 0, 2, 3, 1, 2, 2])
        self.assertEqual(self.df.goal_diff.tolist(), [1, 0, 0, -3, 1, 0, 2])

    def test_missing_table_counts_and_explains_gaps(self):
        t = explore.missing_table(self.df)
        self.assertEqual(t.loc["b365c_h", "missing"], 7)
        self.assertEqual(t.loc["b365c_h", "percent"], 100.0)
        self.assertIn("closing odds", t.loc["b365c_h", "reason"])
        self.assertEqual(t.loc["home_goals", "missing"], 0)
        self.assertEqual(t.loc["home_goals", "reason"], "")

    def test_unknown_gap_is_flagged(self):
        df = self.df.copy()
        df.loc[0, "home_shots"] = np.nan
        self.assertIn("unexplained", explore.missing_table(df).loc["home_shots", "reason"])

    def test_schedule_table_finds_missing_matches(self):
        t = explore.schedule_table(self.df)
        self.assertEqual(t.loc["A", "full_schedule"], 6)
        self.assertEqual(t.loc["A", "missing"], 1)
        self.assertEqual(t.loc["B", "missing"], 0)

    def test_mode(self):
        self.assertEqual(explore.mode(pd.Series([1, 2, 2, 3])), 2)
        self.assertEqual(explore.mode(pd.Series([3, 1, 1, 3])), 1)  # tie -> smallest
        self.assertEqual(explore.mode(pd.Series([0.501, 0.499, 0.7]), decimals=1), 0.5)
        self.assertTrue(np.isnan(explore.mode(pd.Series([np.nan]))))

    def test_stats_table_matches_pandas(self):
        t = explore.stats_table(self.df)
        self.assertEqual(list(t.columns), ["n", "mean", "std", "median", "mode", "min", "max", "skew"])
        self.assertEqual(set(t.index), set(explore.VARIABLES))
        self.assertAlmostEqual(t.loc["home_goals", "mean"], self.df.home_goals.mean())
        self.assertAlmostEqual(t.loc["home_goals", "std"], self.df.home_goals.std())
        self.assertEqual(t.loc["total_goals", "mode"], 2)
        self.assertEqual(t.loc["home_goals", "n"], 7)

    def test_stats_by_season_and_wide_view(self):
        long = explore.stats_by_season(self.df)
        self.assertEqual(len(long), 2 * len(explore.VARIABLES))
        a = long[(long.season == "A") & (long.variable == "home_goals")].iloc[0]
        self.assertAlmostEqual(a["mean"], 0.8)
        wide = explore.season_means(long)
        self.assertEqual(list(wide.columns), ["A", "B"])
        self.assertTrue(wide.loc["home_goals", "A"].startswith("0.80 ("))

    def test_result_counts_add_up(self):
        t = explore.result_counts(self.df)
        self.assertEqual(t.loc["all seasons", ["home_wins", "draws", "away_wins"]].tolist(), [3, 3, 1])
        pct = t[["home_win_%", "draw_%", "away_win_%"]].sum(axis=1)
        self.assertTrue(np.allclose(pct, 100, atol=0.2))

    def test_top_scorelines(self):
        t = explore.top_scorelines(self.df, n=2)
        self.assertEqual(t.index[0], "1-1")
        self.assertEqual(t.loc["1-1", "matches"], 2)
        self.assertEqual(len(t), 2)


if __name__ == "__main__":
    unittest.main()
