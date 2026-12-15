import json
import unittest

import numpy as np
from challenge import ROOT, REGRESSION, protocol
from src.validation.simulation import simulate
from src.validation.benchmark import sample, compare
from src.validation.deficit import risk, remove_periodic


class DeficitTest(unittest.TestCase):
    def test_causal(self):
        x = np.random.default_rng(32).normal(size=(3, 8, 24, 10))
        scores = risk(x)
        self.assertFalse(scores[:, :2].any())
        for day in range(3, 8):
            np.testing.assert_allclose(risk(x[:, :day]), scores[:, :day])
        x[:, :3] *= 10
        np.testing.assert_allclose(risk(x)[:, -1], scores[:, -1])

    def test_drift_and_persistence(self):
        x = np.zeros((1, 5, 2, 10))
        x[0, :, 0, 8] = 3 + 2 * np.arange(5)
        x[0, :, 1, 4] = 1
        x[0, -1, 0, 4] = 1
        cutoff = protocol()["threshold"]
        self.assertLess(risk(x).max(), cutoff)
        x[0, -2, 0, 4] = 1
        self.assertGreater(risk(x)[0, -1, 0], cutoff)
        x[..., 4] = 0
        x[0, :, 0, 8] = np.arange(5) ** 2
        self.assertGreater(risk(x)[0, -1, 0], cutoff)
        x[..., 9] = 30
        self.assertLess(risk(x).max(), cutoff)

    def test_narrowband(self):
        t = np.arange(90)
        current = np.random.default_rng(8).uniform(5, 85, (1, 90))
        clean = 3 + 0.3 * current + t / 100
        noisy = clean + 12 * np.sin(2 * np.pi * t / 9)
        estimate = remove_periodic(noisy[..., None], current)
        self.assertLess(np.std(estimate[..., 0] - clean), 0.5)

    def test_original_challenge(self):
        cfg = protocol()
        reference = json.loads((ROOT / "config/frozen_v131.json").read_text())
        group = sample("challenge", REGRESSION)
        meta, x, v = simulate("challenge", REGRESSION)
        np.testing.assert_array_equal(x, group[1][..., :8])
        np.testing.assert_array_equal(v, group[2])
        for field in meta:
            np.testing.assert_array_equal(meta[field], group[0][field])
        metrics, cases = compare(group, reference, cfg)
        old = metrics["1.3.1"]
        self.assertEqual((old["detected"], old["false_alarms"]), (21, 1))
        m = metrics["3.2"]
        self.assertTrue(m["pass"])
        self.assertEqual(m["located"], 30)
        self.assertEqual(m["false_alarms"], 0)
        for kind in ("ISC_MILD", "SELF_DISCHARGE"):
            self.assertEqual(m["by_kind"][kind]["hits"], 12)
        self.assertEqual(
            sum(c["previous"] == "漏检" and c["status"] == "正确定位" for c in cases), 9
        )
