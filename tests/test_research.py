import unittest, json
from pathlib import Path
import numpy as np
import torch
from research import LOOK, H, DLinear, LSTM, PatchTST, windows
from src.phm.life import reference_rul


class ForecastTests(unittest.TestCase):
    def test_network_shapes(self):
        torch.set_num_threads(1)
        for cls in [DLinear, LSTM, PatchTST]:
            x = torch.ones((2, LOOK))
            y = cls().eval()(x)
            self.assertEqual(tuple(y.shape), (2, H))
            self.assertTrue(torch.isfinite(y).all())

    def test_causal_alignment(self):
        refs = [np.linspace(2.0, 1.1, 100), np.linspace(2.0, 1.3, 150)]
        seq = np.linspace(2.0, 1.2, 100)
        np.testing.assert_array_equal(
            reference_rul(seq, refs)[:45], reference_rul(seq[:45], refs)
        )

    def test_fold_exclusion(self):
        stats = json.loads(
            (
                Path(__file__).resolve().parents[1] / "reports/phm/research.json"
            ).read_text()
        )
        self.assertEqual(sum(r["n_windows"] for r in stats["cells"].values()), 472)
        for cell, r in stats["cells"].items():
            self.assertEqual(set(r["training"]), set(stats["cells"]) - {cell})
            self.assertEqual(
                set(r["models"]), {"Persistence", "LSTM", "DLinear", "PatchTST"}
            )

    def test_strict_forecast(self):
        w = windows(np.arange(50))
        self.assertTrue(np.all(w[:, LOOK - 1] < w[:, LOOK]))
        self.assertEqual(len(w), 9)
