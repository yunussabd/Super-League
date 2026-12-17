"""
Unit tests for src/fetch_apifootball.py, with made-up API answers (no network, no key).

Run from the repository folder:  python -m unittest discover -s tests -v
"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import fetch_apifootball as fa  # noqa: E402
from merge_xg import read_footystats  # noqa: E402


def fixture(fid, home, away, hg, ag, status="FT", ts=1660000000):
    return {"fixture": {"id": fid, "timestamp": ts, "status": {"short": status}},
            "teams": {"home": {"id": fid * 10, "name": home}, "away": {"id": fid * 10 + 1, "name": away}},
            "goals": {"home": hg, "away": ag}}


def statistics(fid, home_xg, away_xg):
    def team(tid, xg):
        stats = [{"type": "Shots on Goal", "value": 5}]
        if xg is not None:
            stats.append({"type": "expected_goals", "value": xg})
        return {"team": {"id": tid}, "statistics": stats}
    return [team(fid * 10, home_xg), team(fid * 10 + 1, away_xg)]


FIXTURES = [fixture(1, "Galatasaray", "Fenerbahce", 2, 1),
            fixture(2, "Istanbul Basaksehir", "Goztepe", 0, 0, ts=1660100000),
            fixture(3, "Besiktas", "Rizespor", 3, 0, status="AWD"),     # awarded: no statistics asked
            fixture(4, "Kasimpasa", "Sivasspor", 1, 1, status="NS")]    # not started


class FakeClient:
    """Answers like the API; `batch` False imitates a plan where ids= gives no statistics."""

    def __init__(self, stats, batch=True, quota_after=None):
        self.stats, self.batch, self.quota_after, self.calls = stats, batch, quota_after, []

    def get(self, endpoint, **params):
        self.calls.append((endpoint, params))
        body = {"errors": []}
        if endpoint == "fixtures" and "ids" in params:
            ids = [int(i) for i in params["ids"].split("-")]
            body["response"] = [dict(f, statistics=self.stats[f["fixture"]["id"]] if self.batch else [])
                                for f in FIXTURES if f["fixture"]["id"] in ids]
        elif endpoint == "fixtures/statistics":
            body["response"] = self.stats[params["fixture"]]
        if self.quota_after is not None and len(self.calls) >= self.quota_after:
            body["_quota_reached"] = True
        return body


class TestParsing(unittest.TestCase):
    def test_xg_from_statistics(self):
        self.assertEqual(fa.xg_from_statistics(statistics(1, "1.85", "0.40"), 10), (1.85, 0.40))
        self.assertEqual(fa.xg_from_statistics(statistics(1, None, "0.40"), 10), (None, 0.40))
        self.assertEqual(fa.xg_from_statistics([], 10), (None, None))

    def test_season_table_layout_matches_merge_xg(self):
        stats = {1: statistics(1, "1.85", "0.40"), 2: statistics(2, "0.70", "1.10")}
        table = fa.season_table(FIXTURES, stats)
        self.assertEqual(table.status.tolist(), ["complete", "complete", "awd", "ns"])
        self.assertEqual(table.team_a_xg.iloc[0], 1.85)
        with tempfile.TemporaryDirectory() as tmp:
            table.to_csv(Path(tmp) / "apifootball_2022.csv", index=False)
            fs = read_footystats(Path(tmp))          # the merge script reads this file as it is
        self.assertEqual(len(fs), 2)                  # only finished matches
        self.assertEqual(fs.home_xg.tolist(), [1.85, 0.70])


class TestDownload(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old_cache, fa.CACHE = fa.CACHE, Path(self.tmp.name)
        self.stats = {1: statistics(1, "1.85", "0.40"), 2: statistics(2, "0.70", "1.10")}

    def tearDown(self):
        fa.CACHE = self.old_cache
        self.tmp.cleanup()

    def test_batch_download_and_cache(self):
        client = FakeClient(self.stats)
        got = fa.download_statistics(client, 2022, FIXTURES)
        self.assertEqual(sorted(got), [1, 2])                          # finished matches only
        self.assertEqual(len(client.calls), 1)                         # both in one ids= request
        again = FakeClient(self.stats)
        fa.download_statistics(again, 2022, FIXTURES)
        self.assertEqual(again.calls, [])                              # all from the cache

    def test_falls_back_to_one_request_per_match(self):
        client = FakeClient(self.stats, batch=False)
        got = fa.download_statistics(client, 2022, FIXTURES)
        self.assertEqual([c[0] for c in client.calls],
                         ["fixtures", "fixtures/statistics", "fixtures/statistics"])
        self.assertEqual(fa.xg_from_statistics(got[2], 20), (0.70, 1.10))

    def test_stops_at_daily_limit_and_resumes(self):
        client = FakeClient(self.stats, batch=False, quota_after=2)
        with self.assertRaises(fa.QuotaReached):
            fa.download_statistics(client, 2022, FIXTURES)
        resumed = FakeClient(self.stats, batch=False)
        fa.download_statistics(resumed, 2022, FIXTURES)
        self.assertEqual(len([c for c in resumed.calls if c[0] == "fixtures/statistics"]), 1)


if __name__ == "__main__":
    unittest.main()
