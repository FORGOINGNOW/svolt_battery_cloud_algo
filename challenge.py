"""Frozen 3.2 acceptance run. No fitting or threshold search on evaluated vehicles."""

import argparse
import json
import uuid
import numpy as np
from validate import persist, encode, ROOT
from src.validation.simulation import FEATURES
from src.validation.deficit import enrich
from src.validation.benchmark import (
    BLIND,
    VALIDATION,
    DEVELOPMENT,
    REGRESSION,
    challenge,
    sample,
    compare,
    combine,
)


def protocol():
    cfg = json.loads((ROOT / "config/deficit_v32.json").read_text())
    splits = [DEVELOPMENT, VALIDATION, BLIND, (REGRESSION,)]
    seeds = sum(splits, ())
    if (
        len(seeds) != len(set(seeds))
        or any(
            list(k) != cfg[name]
            for k, name in zip(splits, ["development", "validation", "blind"])
        )
        or cfg["regression"] != REGRESSION
    ):
        raise ValueError("Seed manifest mismatch")
    return cfg


def run(legacy=None):
    policy = protocol()
    reference = json.loads((ROOT / "config/frozen_v131.json").read_text())
    data = {
        split: sample(split, REGRESSION)
        for split in ["challenge", "test", "validation"]
    }
    if legacy is not None:
        data["legacy"] = legacy
    data["verification"] = challenge(VALIDATION)
    batches = []
    by_seed = {}
    for seed in BLIND:
        group = sample("challenge", seed)
        by_seed[str(seed)] = compare(group, reference, policy)[0]
        batches.append(group)
    data["blind"] = combine(batches)
    ids = np.concatenate([g[0]["vin"] for g in data.values()])
    if len(set(ids)) != len(ids):
        raise ValueError("Repeated VIN")
    result = dict(
        run_id=uuid.uuid4().hex,
        protocol="window-v3.2",
        seed=REGRESSION,
        features=FEATURES + ["相对电量缺口 ‰", "拟合残差 mV"],
        models={"3.2": policy, "1.3.1": reference},
        metrics={},
        cases={},
        by_seed=by_seed,
        sizes={k: len(v[0]["vin"]) for k, v in data.items()},
    )
    for name, group in data.items():
        metrics, cases = compare(group, reference, policy)
        result["metrics"][name] = metrics
        result["cases"][name] = cases
        m = metrics["3.2"]
        print(
            name,
            m["detected"],
            "/",
            m["positives"],
            "FP",
            m["false_alarms"],
            "/",
            m["vehicles"] - m["positives"],
            "located",
            m["located"],
            flush=True,
        )
    old = result["metrics"]["challenge"]["1.3.1"]
    if (old["detected"], old["false_alarms"]) != (21, 1):
        raise ValueError("1.3.1 challenge baseline changed")
    result["passed"] = all(
        result["metrics"][name]["3.2"]["pass"]
        for name in ["challenge", "test", "verification", "blind"]
    )
    return result, data


def register(c, result, data):
    from src.db import read

    prior = read(c, "SELECT source_run FROM phm_models WHERE version_id='1.3.1'").iloc[
        0, 0
    ]
    # The eight original channels must reproduce the exact archived challenge.
    archive = read(
        c,
        "SELECT vin,day_no,features_json FROM algo_validation_windows WHERE run_id=%s AND cohort='challenge' ORDER BY vin,day_no",
        (prior,),
    )
    meta, x, v = data["challenge"]
    if archive.vin.tolist() != np.repeat(meta["vin"], x.shape[1]).tolist():
        raise ValueError("Challenge VIN mismatch")
    original = np.array(
        [json.loads(row)["x"] for row in archive.features_json]
    ).reshape(x.shape[:3] + (8,))
    np.testing.assert_allclose(x[..., :8], original, rtol=1e-8, atol=1e-8)
    print("Verified original challenge features", original.shape, flush=True)
    persist(c, result, data)
    if result["passed"]:
        params = dict(**result["models"]["3.2"], case_run=prior)
        metrics = {k: v["3.2"] for k, v in result["metrics"].items()}
        c.cursor().execute(
            """INSERT INTO phm_models(version_id,source_run,params,metrics)
            VALUES ('3.2',%s,%s,%s) ON DUPLICATE KEY UPDATE version_id=version_id""",
            (result["run_id"], encode(params), encode(metrics)),
        )
        c.commit()


def report(result, out):
    out.mkdir(parents=True, exist_ok=True)
    summary = {k: v for k, v in result.items() if k != "cases"}
    summary["cases"] = result["cases"]["challenge"]
    (out / "results.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
    template = (ROOT / "templates/challenge.html").read_text("utf8")
    (out / "index.html").write_text(
        template.replace("__DATA__", encode(summary).replace("<", r"\u003c")),
        encoding="utf8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.offline:
        result, _ = run()
    else:
        from src.db import connect
        from src.validation.replay import replay

        with connect() as c:
            legacy = enrich(lambda observer: replay(c, observe=observer))
            c.commit()
            result, data = run(legacy)
            register(c, result, data)
    report(
        result,
        ROOT / "reports" / ("challenge-offline" if args.offline else "challenge"),
    )
    if not result["passed"]:
        raise SystemExit("Failed recall / false positive gate")
    print("PASS", result["run_id"])
