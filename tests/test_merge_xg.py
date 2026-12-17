"""
Unit tests for src/merge_xg.py, on a small made-up FootyStats file.

The real FootyStats files are licensed and never in the repository, so these
tests build a fake Matches CSV with the same column names in a temporary folder.

Run from the repository folder:  python -m unittest discover -s tests -v
"""
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from merge_xg import fold, merge_xg, read_footystats, season_of, team_name  # noqa: E402

KNOWN = ["Besiktas", "Buyuksehyr", "Goztep", "Rizespor", "Fenerbahce", "Istanbulspor", "Ad. Demirspor"]


def ts(text):
    """Unix timestamp of a Turkish local time, as FootyStats stores kick-off times."""
    return int(pd.Timestamp(text, tz="Europe/Istanbul").timestamp())


def matches_table():
    rows = [
        (1, "2021/22", "2021-08-13", "Besiktas", "Rizespor", 3, 0),
        (2, "2021/22", "2021-08-14", "Goztep", "Buyuksehyr", 1, 1),
        (3, "2021/22", "2021-08-15", "Fenerbahce", "Ad. Demirspor", 2, 1),   # score differs in FootyStats
        (4, "2021/22", "2021-08-16", "Istanbulspor", "Besiktas", 0, 2),      # no FootyStats row
        (5, "2022/23", "2022-08-06", "Rizespor", "Besiktas", 1, 2),          # same pair as id 1, other season
    ]
    df = pd.DataFrame(rows, columns=["match_id", "season", "date", "home", "away", "home_goals", "away_goals"])
    df["date"] = pd.to_datetime(df["date"])
    return df


def footystats_csv(folder):
    rows = [
        # timestamp, status, home, away, home goals, away goals, home xG, away xG
        (ts("2021-08-13 21:45"), "complete", "Beşiktaş", "Çaykur Rizespor", 3, 0, 2.41, 0.37),
        (ts("2021-08-14 00:30"), "complete", "Göztepe", "İstanbul Başakşehir", 1, 1, 1.10, 0.95),
        (ts("2021-08-15 20:00"), "complete", "Fenerbahçe", "Adana Demirspor", 2, 2, 1.80, 1.20),
        (ts("2021-08-20 20:00"), "complete", "Beşiktaş JK", "Göztepe", 0, 0, 0, 0),  # no xG recorded
        (ts("2021-09-01 20:00"), "suspended", "Göztepe", "Beşiktaş", 0, 0, -1, -1),  # not played
        (ts("2022-08-06 19:00"), "complete", "Çaykur Rizespor", "Beşiktaş", 1, 2, 0.88, 1.64),
    ]
    df = pd.DataFrame(rows, columns=["timestamp", "status", "home_team_name", "away_team_name",
                                     "home_team_goal_count", "away_team_goal_count", "team_a_xg", "team_b_xg"])
    df["date_GMT"] = "unused"
    df.to_csv(folder / "turkey-super-lig-matches-2021-to-2023-stats.csv", index=False)


class TestHelpers(unittest.TestCase):
    def test_fold_turkish_letters(self):
        self.assertEqual(fold("İstanbul Başakşehir"), "istanbul basaksehir")
        self.assertEqual(fold("Çaykur Rizespor"), "caykur rizespor")
        self.assertEqual(fold("Ad. Demirspor"), "ad demirspor")

    def test_team_name(self):
        self.assertEqual(team_name("Beşiktaş", KNOWN), "Besiktas")
        self.assertEqual(team_name("Beşiktaş JK", KNOWN), "Besiktas")
        self.assertEqual(team_name("Göztepe", KNOWN), "Goztep")
        self.assertEqual(team_name("İstanbul Başakşehir", KNOWN), "Buyuksehyr")
        self.assertEqual(team_name("İstanbulspor", KNOWN), "Istanbulspor")
        self.assertIsNone(team_name("Some New Club", KNOWN))

    def test_season_of(self):
        self.assertEqual(season_of(pd.Timestamp("2021-08-13")), "2021/22")
        self.assertEqual(season_of(pd.Timestamp("2022-05-22")), "2021/22")
        self.assertEqual(season_of(pd.Timestamp("2025-08-08")), "2025/26")


class TestMerge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        folder = Path(cls.tmp.name)
        footystats_csv(folder)
        cls.fs = read_footystats(folder)
        cls.merged, cls.report = merge_xg(matches_table(), cls.fs)
        cls.by_id = cls.merged.set_index("match_id")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_rows_and_order_unchanged(self):
        self.assertEqual(self.merged.match_id.tolist(), [1, 2, 3, 4, 5])
        self.assertIn("home_xg", self.merged.columns)
        self.assertIn("away_xg", self.merged.columns)

    def test_xg_attached_to_the_right_match(self):
        self.assertAlmostEqual(self.by_id.loc[1, "home_xg"], 2.41)
        self.assertAlmostEqual(self.by_id.loc[1, "away_xg"], 0.37)
        self.assertAlmostEqual(self.by_id.loc[5, "home_xg"], 0.88)   # same teams, next season

    def test_late_kick_off_still_matches(self):
        # 00:30 Turkish time is the next calendar day: within the allowed date gap
        self.assertAlmostEqual(self.by_id.loc[2, "away_xg"], 0.95)

    def test_score_mismatch_gets_no_xg(self):
        self.assertTrue(pd.isna(self.by_id.loc[3, "home_xg"]))
        self.assertEqual(len(self.report["score_mismatch"]), 1)

    def test_missing_footystats_row(self):
        self.assertTrue(pd.isna(self.by_id.loc[4, "home_xg"]))
        self.assertEqual(self.report["not_in_footystats"].home.tolist(), ["Istanbulspor"])

    def test_unplayed_and_zero_xg_rows(self):
        self.assertEqual(len(self.fs), 5)                            # the suspended fixture is dropped
        zero = self.fs[self.fs.fs_away == "Göztepe"]
        self.assertTrue(zero.home_xg.isna().all())                   # 0 / 0 means no xG recorded
        self.assertEqual(self.report["footystats_unused"], 1)        # Beşiktaş JK - Göztepe

    def test_unknown_team_is_reported(self):
        fs = self.fs.copy()
        fs.loc[0, "fs_home"] = "Some New Club"
        _, report = merge_xg(matches_table(), fs)
        self.assertEqual(report["unknown_teams"], ["Some New Club"])

    def test_duplicate_pair_raises(self):
        fs = pd.concat([self.fs, self.fs.iloc[[0]]], ignore_index=True)
        with self.assertRaises(ValueError):
            merge_xg(matches_table(), fs)

    def test_date_too_far_apart_gets_no_xg(self):
        fs = self.fs.copy()
        fs.loc[0, "date"] = pd.Timestamp("2021-08-20")
        merged, report = merge_xg(matches_table(), fs)
        self.assertTrue(pd.isna(merged.set_index("match_id").loc[1, "home_xg"]))
        self.assertEqual(len(report["date_mismatch"]), 1)


if __name__ == "__main__":
    unittest.main()
