import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import poisson

from src.data_preprocessing import build_features
from src.evaluate import metrics
from src.feature_engineering import FIFARankings, Ratings, ShootoutTracker
from src.modeling import fit_candidate
from src.predict import load_artifact, predict_match


class ChronologyTests(unittest.TestCase):
    def test_rankings_exclude_same_day_and_future_releases(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fifa.csv"
            pd.DataFrame(
                {
                    "team": ["Brazil"] * 3,
                    "date": ["2020-01-01", "2020-02-01", "2020-03-01"],
                    "total_points": [100, 200, 300],
                }
            ).to_csv(path, index=False)
            fifa = FIFARankings(path)
            self.assertEqual(
                fifa.get_fifa("Brazil", pd.Timestamp("2020-02-01"))[0], 100
            )
            self.assertEqual(
                fifa.get_fifa("Brazil", pd.Timestamp("2020-02-02"))[0], 200
            )

    def test_same_date_matches_use_identical_prior_history(self):
        matches = pd.DataFrame(
            {
                "date": pd.to_datetime(["2020-01-01", "2020-01-01", "2020-01-02"]),
                "home_team": ["A"] * 3,
                "away_team": ["B"] * 3,
                "home_score": [2, 0, 1],
                "away_score": [0, 3, 0],
                "neutral": [True] * 3,
            }
        )
        features, _, _, _ = build_features(matches, None)
        self.assertEqual(features[0], features[1])
        changed = matches.copy()
        changed.loc[2, "home_score"] = 9
        changed_features, _, _, _ = build_features(changed, None)
        self.assertEqual(features, changed_features)
        self.assertNotEqual(features[1], features[2])

    def test_shootouts_respect_cutoff_and_smooth_zero_wins(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "shootouts.csv"
            pd.DataFrame(
                {
                    "date": ["2020-01-01", "2020-02-01", "2020-03-01"],
                    "home_team": ["A"] * 3,
                    "away_team": ["B"] * 3,
                    "winner": ["B", "B", "A"],
                }
            ).to_csv(path, index=False)
            tracker = ShootoutTracker(path, before="2020-03-01")
            self.assertEqual(tracker.stats("A")["total"], 2)
            self.assertAlmostEqual(tracker.stats("A")["win_rate"], 2 / 6)
            self.assertEqual(tracker.stats("C")["win_rate"], 0.5)

    def test_calibration_uses_later_observations(self):
        dates = pd.date_range("2010-01-01", periods=144, freq="MS")
        features = np.arange(1440).reshape(144, 10)
        labels = np.arange(144) % 3

        class RecordingEstimator:
            def fit(self, x, y):
                self.last_fit_row = x[-1, 0]
                return self

            def predict_proba(self, x):
                self.first_calibration_row = x[0, 0]
                return np.tile([0.4, 0.3, 0.3], (len(x), 1))

        estimator = RecordingEstimator()
        with patch("src.modeling.build_ensemble", return_value=estimator):
            model = fit_candidate("calibrated_ensemble", features, labels, dates)
        self.assertGreater(estimator.first_calibration_row, estimator.last_fit_row)
        self.assertGreater(model.temperature, 0)

    def test_calibration_counts_include_probability_endpoints(self):
        result = metrics(np.array([0, 1, 2]), np.eye(3))
        self.assertEqual(result["brier"], 0)
        for outcome in result["calibration"].values():
            self.assertEqual(sum(item["count"] for item in outcome["bins"]), 3)
            self.assertEqual(outcome["ece"], 0)


class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifact = load_artifact()

    def test_zero_win_shootout_pair_and_probability_totals(self):
        for home, away in [("Austria", "Burundi"), ("Brazil", "France")]:
            for knockout in (False, True):
                with self.subTest(home=home, away=away, knockout=knockout):
                    result = predict_match(
                        home, away, is_knockout=knockout, artifact=self.artifact
                    )
                    values = list(result["probabilities"].values())
                    self.assertTrue(all(np.isfinite(values)))
                    self.assertAlmostEqual(sum(values), 1)
                    if knockout:
                        advance = result["knockout_advance"]
                        self.assertAlmostEqual(advance[home] + advance[away], 1)
                        self.assertTrue(0 < advance[home] < 1)
                    else:
                        self.assertIsNone(result["knockout_advance"])

    def test_goal_markets_include_scores_above_five(self):
        artifact = dict(self.artifact)
        ratings = Ratings()
        ratings.elo["Brazil"], ratings.elo["France"] = 4000, 0
        artifact["ratings"] = ratings
        result = predict_match("Brazil", "France", artifact=artifact)
        self.assertAlmostEqual(result["over_2_5_prob"], poisson.sf(2, 4.5 + 0.2))
        self.assertAlmostEqual(
            result["btts_prob"], (1 - np.exp(-4.5)) * (1 - np.exp(-0.2))
        )

    def test_invalid_teams_have_actionable_errors(self):
        for pair in [("Brazil", "Brazil"), ("Unknown nation", "France")]:
            with self.assertRaises(ValueError):
                predict_match(*pair, artifact=self.artifact)


if __name__ == "__main__":
    unittest.main()
