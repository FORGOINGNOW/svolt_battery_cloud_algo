"""PHM unit tests and opt-in integration tests. All DB mutations roll back."""

import os, unittest, uuid, json
import numpy as np
from fastapi import HTTPException
from fastapi.testclient import TestClient
from src.phm.life import life, simulated
from src.phm.stream import Batch, Frame, ingest
from src.db import connect
from server import app, db, one, rows, review, Review, Replay, backtest


def samples(n=721):
    return [
        dict(
            ts=1700000000 + 10 * k,
            current=0,
            soc=96,
            volts=[3.45] * 23 + [3.45 - 0.004 * k / 360],
            temps=[25] * 8,
        )
        for k in range(n)
    ]


class LifeTest(unittest.TestCase):
    def test_no_future(self):
        q = np.linspace(2, 1.4, 101)
        sm, rul, end = life(q)
        self.assertEqual(rul[:40], life(q[:40])[1])
        self.assertEqual(rul[end - 1], 0)
        self.assertEqual(rul[60], end - 61)

    def test_censor(self):
        self.assertIsNone(life(np.linspace(1.8, 2.0, 45))[1][-1])
        self.assertIsNone(life([2] * 50)[2])
        with self.assertRaises(ValueError):
            life([np.nan])

    def test_scenarios(self):
        a = list(simulated(["A"], 100))
        self.assertEqual(len(a), 100)
        self.assertGreater(a[-1][4], a[0][4])
        self.assertLess(a[-1][3], a[0][3])
        self.assertAlmostEqual(a[-1][5], a[-1][4] * 266)


class ServiceTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_schema(self):
        f = samples(1)[0]
        for field, bad in [
            ("volts", [3.4] * 23),
            ("temps", [215] * 8),
            ("ts", 1),
            ("total", 120),
            ("balance", [25]),
        ]:
            with self.assertRaises(ValueError):
                Frame(**{**f, field: bad})

    def test_bad_scene(self):
        r = self.client.post(
            "/api/v1/detect/isc", json=dict(vin="X", frames=samples(90))
        )
        self.assertEqual(r.status_code, 422)

    def test_rest(self):
        data = dict(vin="X", frames=samples())
        result = self.client.post("/api/v1/detect/self-discharge", json=data).json()
        self.assertEqual(result["cell"], 24)
        self.assertGreater(result["level"], 0)
        data["frames"][45]["balance"] = [24]
        self.assertEqual(
            self.client.post("/api/v1/detect/self-discharge", json=data).json()[
                "level"
            ],
            0,
        )

    def test_wrong_origin(self):
        self.assertEqual(
            self.client.post(
                "/api/v1/telemetry", json={}, headers={"Origin": "https://example.org"}
            ).status_code,
            403,
        )

    def test_drive(self):
        data = samples(90)
        for k, f in enumerate(data):
            f["current"] = 20 + 40 * (k % 2)
        r = self.client.post("/api/v1/detect/isc", json=dict(vin="X", frames=data))
        self.assertEqual(r.status_code, 200)
        self.assertIn("r0", r.json()["evidence"])


@unittest.skipUnless(
    os.getenv("PHM_DB_TEST") == "1", "requires initialized local MySQL"
)
class DatabaseTest(unittest.TestCase):
    def setUp(self):
        self.c = connect()
        self.vin = "CHECK-" + uuid.uuid4().hex[:12].upper()
        app.dependency_overrides[db] = lambda: self.c
        self.client = TestClient(app)

    def tearDown(self):
        app.dependency_overrides.clear()
        self.c.rollback()
        self.c.close()

    def push(self, seq):
        return ingest(self.c, Batch(vin=self.vin, frames=seq))

    def test_checkpoint_and_late(self):
        data = samples(740)
        self.push(data[:720])
        self.assertFalse(self.push(data[721:])["events"])
        result = self.push([data[720]])
        self.assertTrue(result["replayed"])
        self.assertEqual(result["events"][0]["cell"], 24)
        self.assertEqual(self.push(data)["accepted"], 0)
        self.assertEqual(
            one(self.c, "SELECT COUNT(*) n FROM phm_events WHERE vin=%s", (self.vin,))[
                "n"
            ],
            1,
        )
        with self.assertRaises(HTTPException):
            self.push([{**data[0], "soc": 40}])
        with self.assertRaises(HTTPException):
            self.push([{**data[0], "ts": 1600000000}])

    def test_restore_and_recover(self):
        data = samples()
        self.push(data[:240])
        self.assertTrue(self.push(data[240:])["level"])
        clean = samples(180)
        for i, s in enumerate(clean):
            s.update(
                ts=data[-1]["ts"] + 10 * (i + 1),
                current=20 + 40 * (i % 2),
                volts=[3.3] * 24,
            )
        self.assertEqual(self.push(clean[:90])["events"], [])
        self.assertEqual(self.push(clean[90:])["events"][0]["level"], 0)

    def test_feedback(self):
        case = one(
            self.c,
            "SELECT * FROM phm_cases WHERE outcome='漏检' AND state='OPEN' AND source_key LIKE %s LIMIT 1",
            ("%/challenge/%",),
        )

        def submit(rev, decision):
            return self.client.post(
                "/api/v1/cases/" + str(case["id"]) + "/review",
                json=dict(
                    revision=rev,
                    reviewer="自动化测试",
                    verdict=decision,
                    note="回滚测试",
                ),
            )

        rev = case["revision"]
        self.assertEqual(submit(rev, "MISSED").status_code, 200)
        self.assertEqual(submit(rev, "WATCH").status_code, 409)
        self.assertEqual(submit(rev + 1, "CLOSED").status_code, 200)
        metrics = backtest(Replay(version="1.3.1", cohort="challenge"), self.c)
        self.assertTrue(any(a["id"] == case["id"] for a in metrics["reviewed"]))
        self.assertEqual(metrics["detected"], 21)
        self.assertEqual(metrics["false_alarms"], 1)

        upgraded = backtest(Replay(version="3.2", cohort="challenge"), self.c)
        self.assertTrue(
            any(a["id"] == case["id"] and a["agrees"] for a in upgraded["reviewed"])
        )
        self.assertEqual(upgraded["located"], 30)
        self.assertEqual(upgraded["false_alarms"], 0)

    def test_holdout(self):
        m = backtest(Replay(version="3.2", cohort="blind"), self.c)
        self.assertEqual(
            (m["vehicles"], m["detected"], m["false_alarms"]), (1500, 300, 0)
        )
        self.assertTrue(m["pass"])

    def test_model_replay(self):
        for name in ["1.3", "1.3.1", "1.3.1-static"]:
            m = backtest(Replay(version=name, cohort="test"), self.c)
            saved = json.loads(
                one(
                    self.c,
                    "SELECT metrics FROM phm_models WHERE version_id=%s",
                    (name,),
                )["metrics"]
            )["test"]
            self.assertEqual(m["detected"], saved["detected"])
            self.assertEqual(m["false_alarms"], saved["false_alarms"])


if __name__ == "__main__":
    unittest.main()
