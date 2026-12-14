import unittest
import numpy as np
import pandas as pd
from src.stage1_data_simulator import simulate, TYPES
from src.stage2_data_cleaner import clean, repair, unpack
from src.stage3_scene_splitter import split
from src.stage4_feature_engine import ffrls, extract
from src.stage5_algo_models import decide, DEFAULT, folds
from src.stage6_eval_optimizer import evaluate


class BatteryTests(unittest.TestCase):
    def test_short_gap_only(self):
        values = np.array([[3.0], [0.0], [3.2], [0.0], [3.4]])
        repair(values, [1.5, 4.5], np.array([0, 10, 20, 30, 80]))
        self.assertAlmostEqual(values[1, 0], 3.1)
        self.assertTrue(np.isnan(values[3, 0]))

    def test_clean_and_segment(self):
        _, df = simulate(1, "NORMAL", 2)
        frame = clean(df)
        self.assertTrue(frame.collect_time.is_monotonic_increasing)
        self.assertTrue(frame.collect_time.is_unique)
        self.assertEqual(
            set(row[1] for row in split(frame)),
            {"STATIC_REST", "FAST_CHARGE", "CHARGE_END", "SLOW_CHARGE", "DRIVING"},
        )
        self.assertTrue((frame.clean_flag & 4).any())
        self.assertLess(
            np.abs(frame.total_voltage - unpack(frame.cell_voltages).sum(1)).max(), 0.5
        )

    def test_no_bridge(self):
        a = pd.date_range("2026-01-01", periods=400, freq="10s")
        df = pd.DataFrame(
            dict(
                collect_time=a.append(a + pd.Timedelta(seconds=4100)),
                soc=90,
                total_current=0,
                charge_status=3,
            )
        )
        self.assertEqual(list(split(df)), [])

    def test_ffrls(self):
        i = np.tile([10.0, 60.0], 80)
        r = np.array([0.4, 0.42, 1.2])
        v = 3.3 - i[:, None] * r / 1000
        np.testing.assert_allclose(ffrls(i, v), r, atol=0.001)

    def test_rest_polarization_and_units(self):
        hours = np.arange(1080) / 360
        v = np.full((1080, 24), 3.45)
        v[:, 3] -= hours * 0.003
        v[hours < 0.5, 2] += 0.04
        fields = extract(
            dict(
                v=v,
                t=np.full((1080, 8), 25.0),
                hours=hours,
                i=np.zeros(1080),
                s=np.full(1080, 96.0),
            ),
            "STATIC_REST",
        )
        self.assertEqual(fields[-2], 4)
        self.assertAlmostEqual(fields[6], -3, places=3)
        self.assertAlmostEqual(fields[7], 212.8, places=1)

    def test_cell_can_leave_pack_soc_region(self):
        hours = np.arange(1080) / 360
        v = np.full((1080, 24), 3.455)
        v[:, 7] = 3.36 - hours * 0.0005
        fields = extract(
            dict(
                v=v,
                t=np.full((1080, 8), 25.0),
                hours=hours,
                i=np.zeros(1080),
                s=np.full(1080, 96.0),
            ),
            "STATIC_REST",
        )
        self.assertEqual(fields[-2], 8)
        self.assertAlmostEqual(fields[7], 159.6, places=1)

    def test_consecutive_same_cell(self):
        x = pd.DataFrame(
            dict(
                vin=["A", "A", "A", "B"],
                cell_id=[1, 2, 2, 2],
                scene_type="STATIC_REST",
                r0_zscore=0,
                r0_est_max=0,
                baseline=0.5,
                delta_soc_leak=150,
                slope_z=-4,
                post_rest_delta_v=4,
                ml7=0.9,
                unsup=0.8,
            )
        )
        self.assertEqual(
            decide(x, **DEFAULT).level.gt(0).tolist(), [False, False, True, False]
        )

    def test_vehicle_split(self):
        fleet = pd.DataFrame(dict(fault_type=TYPES, vin=range(50)))
        tested = []
        for train, test in folds(fleet):
            self.assertTrue(set(train.vin).isdisjoint(test.vin))
            tested.extend(test.vin)
        self.assertEqual(sorted(tested), list(range(50)))

    def test_drift_counts_as_false_alarm(self):
        fleet = pd.DataFrame(
            dict(
                vin=["x", "y"],
                fault_type=["ISC_MILD", "SENSOR_DRIFT"],
                fault_inject_time=pd.Timestamp("2026-01-02"),
                severe_time=pd.Timestamp("2026-01-05"),
                fault_cell_id=4,
            )
        )
        out = pd.DataFrame(
            dict(
                vin=["x", "y"],
                calc_time=pd.Timestamp("2026-01-04"),
                level=2,
                cell_id=4,
                score=0.9,
            )
        )
        metrics = evaluate(fleet, out)
        self.assertEqual(metrics["fpr"], 1.0)
        self.assertEqual(metrics["localization"], 0.5)
        self.assertEqual(metrics["lead"], 24)
