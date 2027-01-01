"""
Unit tests for src/model_c.py (Model C).

Run from the repository folder:  python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model_c import (TEST_SEASON, added_value, brier, log_loss, paired_test,  # noqa: E402
                     prob_columns, rolling_forecasts)


def made_up_matches(n=600, seed=42):
    """Two seasons where "book" and "good" each see half of the truth and "noise" sees nothing."""
    rng = np.random.default_rng(seed)
    a, b, c = rng.normal(size=(3, n))
    latent = a + b + rng.logistic(size=n)
    m = pd.DataFrame({"season": np.repeat(["2022/23", "2023/24"], n // 2),
                      "result": np.where(latent > 0.6, "H", np.where(latent < -0.6, "A", "D"))},
                     index=pd.RangeIndex(1, n + 1, name="match_id"))
    for name, x in (("book", a), ("good", b), ("noise", c)):
        home, away = 1 / (1 + np.exp(0.6 - x)), 1 / (1 + np.exp(0.6 + x))
        m[prob_columns(name)] = np.column_stack([home, 1 - home - away, away])
    return m


class ModelC(unittest.TestCase):
    def setUp(self):
        self.m = made_up_matches()

    def test_probabilities_are_valid_and_ordered(self):
        for form in ("probabilities", "log-odds"):
            p = rolling_forecasts(self.m, ["book", "good"], form).to_numpy()
            np.testing.assert_allclose(p.sum(axis=1), 1)
            self.assertTrue((p > 0).all())
            home_wins = (self.m.result[self.m.season == "2023/24"] == "H").to_numpy()
            self.assertGreater(p[home_wins, 0].mean(), p[~home_wins, 0].mean())

    def test_first_season_is_training_only(self):
        p = rolling_forecasts(self.m, ["book"])
        self.assertEqual(list(p.index), list(self.m.index[self.m.season == "2023/24"]))

    def test_no_leakage_from_the_forecast_season(self):
        before = rolling_forecasts(self.m, ["book", "good"])
        changed = self.m.copy()
        cur = changed.season == "2023/24"
        changed.loc[cur, "result"] = changed.loc[cur, "result"].map({"H": "A", "D": "H", "A": "D"})
        pd.testing.assert_frame_equal(before, rolling_forecasts(changed, ["book", "good"]))

    def test_locked_season_is_refused(self):
        locked = self.m.assign(season=self.m.season.replace("2023/24", TEST_SEASON))
        with self.assertRaises(ValueError):
            rolling_forecasts(locked, ["book"])

    def test_added_value_finds_information_but_not_noise(self):
        self.assertLess(added_value(self.m, ["book", "good"])["p_value"], 0.001)
        self.assertGreater(added_value(self.m, ["book", "noise"])["p_value"], 0.05)
        self.assertEqual(added_value(self.m, ["book", "good"], "log-odds")["df"], 1)


class Scores(unittest.TestCase):
    def test_log_loss_and_brier(self):
        p = [[0.5, 0.3, 0.2]]
        self.assertAlmostEqual(log_loss(p, ["D"])[0], -np.log(0.3))
        self.assertAlmostEqual(brier(p, ["D"])[0], 0.25 + 0.49 + 0.04)

    def test_paired_test_sign(self):
        m = pd.DataFrame({"x_rps": [0.1, 0.2, 0.1, 0.3], "book_rps": [0.2, 0.25, 0.3, 0.35]})
        t = paired_test(m, "x", "book", "made up")
        self.assertAlmostEqual(t["gap"], -0.1)
        self.assertLess(t["ci_high"], 0)


if __name__ == "__main__":
    unittest.main()
