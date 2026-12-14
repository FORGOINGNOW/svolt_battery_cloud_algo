"""Tests for the lightweight validation path, independent of legacy PyOD."""

import json
import unittest
import numpy as np
from src.validation.physics import drive_features, rest_features
from src.validation.simulation import cohort, SIZES, with_history
from src.validation.evaluation import (
    average_precision,
    evaluate,
    predict,
    fit,
    select,
    sigmoid,
    wilson,
)


class TestSignals(unittest.TestCase):
    def test_disjoint_reproducible_cohorts(self):
        seen = set()
        for split, n in SIZES.items():
            a, _ = cohort(split, 12)
            b, _ = cohort(split, 12)
            for k in a:
                np.testing.assert_array_equal(a[k], b[k])
            self.assertFalse(seen.intersection(a["vin"]))
            seen.update(a["vin"])
            self.assertEqual((a["kind"] >= 5).sum(), n // 5)
        self.assertEqual(len(seen), 1000)

    def test_cross_day_is_causal(self):
        x = np.random.default_rng(42).normal(size=(2, 5, 24, 7))
        old = with_history(x)
        x[:, 4] += 10
        np.testing.assert_array_equal(old[:, :4], with_history(x)[:, :4])
        self.assertTrue((old[:, 0, :, -1] == 0).all())

    def test_temperature_and_relaxation(self):
        t = np.linspace(0, 6, 121)
        temp = 20 + t[None, :]
        u = 3.45 + 0.009 * np.exp(-t / 0.1) + 0.003 * np.exp(-t / 0.65) - 0.0006 * t
        v = (u + (temp - 25) * 0.00008)[:, :, None]
        slope, leak, _, valid = rest_features(
            v, temp, t, np.array([133]), np.array([[False]])
        )
        self.assertAlmostEqual(slope.item(), 0.6, places=7)
        self.assertTrue(valid.item())
        self.assertGreater(leak.item(), 0)
        self.assertLess(leak.item(), 0.6 * 133 / 1.875)

    def test_plateau_and_balancing_are_unavailable(self):
        t = np.linspace(0, 6, 121)
        v = np.tile([3.31, 3.45], (1, len(t), 1))
        _, leak, _, valid = rest_features(
            v, np.full((1, len(t)), 25.0), t, np.array([133]), np.array([[False, True]])
        )
        self.assertFalse(valid.any())
        self.assertTrue(np.isnan(leak).all())

    def test_invalid_time_axis(self):
        with self.assertRaises(ValueError):
            rest_features(np.zeros((1, 12, 24)), None, np.zeros(12), None, None)

    def test_cusum_deficit(self):
        v = np.full((1, 90, 24), 3.3)
        v[0, 40:, 7] -= 0.005
        peak, _ = drive_features(
            v, np.zeros((1, 90)), np.array([25]), np.array([0.5]), np.array([133])
        )
        self.assertEqual(peak.argmax(), 7)
        self.assertGreater(peak.max(), 10)


class TestEvaluation(unittest.TestCase):
    def setUp(self):
        self.meta = dict(
            kind=np.array([5, 7, 2, 0]),
            cell=np.array([0, 1, 1, 0]),
            onset=np.ones(4, dtype=int),
        )
        self.score = np.zeros((4, 3, 2))
        self.score[0, :, 0] = [0.8, 0.9, 0.99]
        self.score[1, 1:, 1] = [0.91, 0.95]
        self.score[2, 2, 0] = 0.92

    def test_first_alarm_before_onset_and_drift(self):
        m, _, _, status = evaluate(self.meta, self.score, 0.75, True)
        self.assertEqual(
            status.tolist(), ["注入前首报", "正确定位", "误报", "未报警对照"]
        )
        self.assertEqual(m["early"], 1)
        self.assertEqual(m["repeat"], 3)
        self.assertEqual(m["fpr"], 0.5)
        self.assertEqual(m["recall"], 0.5)
        self.assertAlmostEqual(m["localization"], 1 / 3)

    def test_average_precision_ties_and_small_sample(self):
        self.assertEqual(
            average_precision(np.array([True, False]), np.array([0.5, 0.5])), 0.5
        )
        self.assertGreater(wilson(0, 160)[1], 0.02)

    def test_no_predictions_is_valid_json(self):
        m, _, _, _ = evaluate(self.meta, self.score, 1.0, True)
        self.assertIsNone(m["p90_days"])
        json.dumps(m, allow_nan=False)

    def test_score_and_attribution_are_reproducible(self):
        x = self.score[..., None]
        model = fit(self.meta, x, [0])
        p, base, phi = predict(model, x)
        z = np.clip((x - model["mean"]) / model["scale"], -8, 8)
        expected = model["beta"][0] + z @ np.array(model["beta"][1:])
        np.testing.assert_allclose(base + phi.sum(-1), expected)
        np.testing.assert_allclose(p, sigmoid(expected))
        before = json.dumps(model)
        self.assertTrue(0 < select(self.meta, p) < 1)
        self.assertEqual(before, json.dumps(model))


if __name__ == "__main__":
    unittest.main()
