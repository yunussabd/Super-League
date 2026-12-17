"""
Unit tests for src/dixon_coles.py (Model B).

Run from the repository folder:  python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import approx_fprime
from scipy.stats import poisson

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dixon_coles import (expected, fit, forecast_season, neg_log_likelihood,  # noqa: E402
                         outcome_probs, tau)


def simulated_league(seed=42, seasons=("2021/22", "2022/23"), home=0.3, rho=0.0):
    """Double round robin of 8 teams per season with known strengths, plus shots on target."""
    rng = np.random.default_rng(seed)
    teams = [f"T{i}" for i in range(8)]
    attack = dict(zip(teams, np.linspace(0.4, -0.4, 8)))
    defence = dict(zip(teams, np.linspace(-0.3, 0.3, 8)))
    rows, day, match_id = [], pd.Timestamp("2021-08-06"), 1
    for season in seasons:
        for rnd in range(2):
            for h in teams:
                for a in teams:
                    if h == a:
                        continue
                    lam = np.exp(home + attack[h] + defence[a])
                    mu = np.exp(attack[a] + defence[h])
                    x, y = rng.poisson(lam), rng.poisson(mu)
                    rows.append({"match_id": match_id, "season": season, "date": day,
                                 "home": h, "away": a, "home_goals": x, "away_goals": y,
                                 "home_sot": x + rng.poisson(3), "away_sot": y + rng.poisson(3),
                                 "result": "H" if x > y else "D" if x == y else "A"})
                    match_id += 1
                    day += pd.Timedelta(days=1)
    return pd.DataFrame(rows), attack, defence


class TestScoreModel(unittest.TestCase):
    def test_tau_only_changes_low_scores(self):
        self.assertAlmostEqual(float(tau(0, 0, 1.5, 1.0, 0.1)), 1 - 1.5 * 1.0 * 0.1)
        self.assertAlmostEqual(float(tau(0, 1, 1.5, 1.0, 0.1)), 1 + 1.5 * 0.1)
        self.assertAlmostEqual(float(tau(1, 0, 1.5, 1.0, 0.1)), 1 + 1.0 * 0.1)
        self.assertAlmostEqual(float(tau(1, 1, 1.5, 1.0, 0.1)), 1 - 0.1)
        self.assertEqual(float(tau(2, 1, 1.5, 1.0, 0.1)), 1.0)

    def test_probabilities_sum_to_one(self):
        for rho in (-0.1, 0.0, 0.1):
            self.assertAlmostEqual(sum(outcome_probs(1.6, 1.1, rho)), 1.0)

    def test_without_correction_it_is_plain_poisson(self):
        goals = np.arange(30)
        grid = np.outer(poisson.pmf(goals, 1.6), poisson.pmf(goals, 1.1))
        expected_draw = np.trace(grid)
        self.assertAlmostEqual(outcome_probs(1.6, 1.1, 0.0)[1], expected_draw, places=6)

    def test_negative_rho_makes_draws_more_likely(self):
        self.assertGreater(outcome_probs(1.4, 1.1, -0.1)[1], outcome_probs(1.4, 1.1, 0.0)[1])

    def test_stronger_home_side_is_favourite(self):
        p_home, _, p_away = outcome_probs(2.2, 0.7, 0.0)
        self.assertGreater(p_home, p_away)


class TestFit(unittest.TestCase):
    def test_gradient_matches_numerical_gradient(self):
        rng = np.random.default_rng(42)
        n, size = 6, 200
        hi = rng.integers(0, n, size)
        ai = (hi + rng.integers(1, n, size)) % n
        x, y = rng.poisson(1.4, size).astype(float), rng.poisson(1.1, size).astype(float)
        w = rng.random(size)
        params = rng.normal(0, 0.2, 2 * n + 2)
        params[-1] = 0.05
        value = lambda p: neg_log_likelihood(p, hi, ai, x, y, w, n)[0]  # noqa: E731
        numeric = approx_fprime(params, value, 1e-6)
        analytic = neg_log_likelihood(params, hi, ai, x, y, w, n)[1]
        np.testing.assert_allclose(analytic, numeric, atol=1e-3)

    def test_recovers_known_strengths(self):
        df, attack, _ = simulated_league(seasons=[f"s{i}" for i in range(6)])
        model = fit(df, "home_goals", "away_goals")
        self.assertTrue(model["converged"])
        self.assertAlmostEqual(model["home"], 0.3, delta=0.08)
        fitted = [model["attack"][t] for t in attack]
        self.assertGreater(np.corrcoef(fitted, list(attack.values()))[0, 1], 0.95)
        self.assertAlmostEqual(sum(model["attack"].values()), 0.0, places=3)

    def test_time_weighting_favours_recent_matches(self):
        df, _, _ = simulated_league()
        old = df.date < df.date.median()
        df.loc[old, "home_goals"] += 3          # very high scoring long ago
        recent = fit(df, "home_goals", "away_goals", xi=0.05)
        flat = fit(df, "home_goals", "away_goals", xi=0.0)
        self.assertLess(recent["home"], flat["home"])

    def test_unknown_team_uses_newcomer_strength(self):
        df, _, _ = simulated_league()
        model = fit(df, "home_goals", "away_goals")
        lam, mu = expected(model, "T0", "Promoted", newcomer=(-0.5, 0.5))
        self.assertAlmostEqual(lam, np.exp(model["home"] + model["attack"]["T0"] + 0.5))
        self.assertAlmostEqual(mu, np.exp(-0.5 + model["defence"]["T0"]))


class TestNoLeakage(unittest.TestCase):
    def test_forecast_ignores_the_match_itself_and_later_matches(self):
        df, _, _ = simulated_league()
        before = forecast_season(df, "2022/23", xi=0.002, extra="sot").set_index("match_id")
        changed = df.copy()
        last_day = changed.date == changed.date.max()
        changed.loc[last_day, ["home_goals", "home_sot"]] += 7   # change the final match only
        after = forecast_season(changed, "2022/23", xi=0.002, extra="sot").set_index("match_id")
        pd.testing.assert_frame_equal(before, after)

    def test_extra_input_needs_enough_history(self):
        df, _, _ = simulated_league()
        df.loc[df.season == "2021/22", ["home_sot", "away_sot"]] = np.nan   # no history at all
        f = forecast_season(df, "2022/23", xi=0.0, extra="sot", min_extra=10_000)
        np.testing.assert_allclose(f.extra_lam, f.lam)                       # falls back to goals
        np.testing.assert_allclose(f.conversion, 1.0)
        g = forecast_season(df, "2022/23", xi=0.0, extra="sot", min_extra=1)
        self.assertGreater(np.abs(g.extra_lam - g.lam).max(), 0)             # uses shots once possible

    def test_every_season_match_is_forecast(self):
        df, _, _ = simulated_league()
        f = forecast_season(df, "2022/23", xi=0.0)
        self.assertEqual(sorted(f.match_id), sorted(df[df.season == "2022/23"].match_id))


if __name__ == "__main__":
    unittest.main()
