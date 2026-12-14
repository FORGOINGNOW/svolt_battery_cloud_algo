"""Run the new validation protocol without changing legacy predictions."""

import argparse
import json
import uuid
from pathlib import Path
import numpy as np
from src.validation.simulation import simulate, FEATURES, KINDS, SIZES
from src.validation.evaluation import VARIANTS, fit, predict, select, evaluate, cases

ROOT = Path(__file__).resolve().parent


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def experiment(seed, legacy=None):
    data = {k: simulate(k, seed) for k in ["train", "validation"]}
    train, x, _ = data["train"]
    val, z, _ = data["validation"]
    reference = json.loads((ROOT / "config/frozen_reference.json").read_text("utf8"))
    if seed == reference["seed"]:
        raise ValueError(
            "Reserved reference seed. Use a fresh seed for paired comparisons."
        )
    models = {"首轮冻结模型": reference["model"]}
    for name, cols in VARIANTS.items():
        model = fit(train, x, cols)
        model["threshold"] = select(val, predict(model, z)[0])
        models[name] = model
    # Both held-out sets are generated only after freezing ALL parameters.
    for split in ["test", "challenge"]:
        data[split] = simulate(split, seed)
    if legacy is not None:
        data["legacy"] = legacy
    ids = np.concatenate([group[0]["vin"] for group in data.values()])
    if np.unique(ids).size != ids.size:
        raise ValueError("VIN overlap")
    result = dict(
        run_id=uuid.uuid4().hex,
        seed=seed,
        protocol="window-v1.3.1",
        sizes=SIZES,
        features=FEATURES,
        models=models,
        metrics={},
        cases={},
    )
    for split, (meta, x, valid) in data.items():
        if split == "train":
            continue
        metrics = {}
        for name, model in models.items():
            pred = predict(model, x)
            if name == "融合":
                stats, rows = cases(meta, x, valid, model, pred, model["threshold"])
                result["cases"][split] = rows
            else:
                stats = evaluate(meta, pred[0], model["threshold"], True)[0]
            stats["unavailable"] = float(1 - valid.mean())
            metrics[name] = stats
        result["metrics"][split] = metrics
    return result, data


def persist(c, result, data):
    run = result["run_id"]
    with c.cursor() as cur:
        for ddl in (ROOT / "sql/validation.sql").read_text("utf8").split(";"):
            if ddl.strip():
                cur.execute(ddl)
        cur.execute(
            "INSERT INTO algo_validation_runs (run_id,seed,protocol,config_json,metrics_json) VALUES (%s,%s,%s,%s,%s)",
            (
                run,
                result["seed"],
                result["protocol"],
                encode({k: result[k] for k in ["models", "features", "sizes"]}),
                encode(result["metrics"]),
            ),
        )
        for split, rows in result["cases"].items():
            cur.executemany(
                "INSERT INTO algo_validation_cases VALUES (%s,%s,%s,%s,%s,%s)",
                [
                    (run, split, r["vin"], r["kind"], r["status"], encode(r))
                    for r in rows
                ],
            )
        for split, (meta, x, valid) in data.items():
            batch = []
            for i, vin in enumerate(meta["vin"]):
                kind = int(meta["kind"][i])
                for d in range(x.shape[1]):
                    payload = dict(x=x[i, d].tolist(), leak_valid=valid[i, d].tolist())
                    batch.append(
                        (
                            run,
                            split,
                            str(vin),
                            d + 1,
                            KINDS[kind],
                            int(meta["cell"][i] + 1) if kind >= 5 else None,
                            int(meta["onset"][i] + 1) if kind >= 5 else None,
                            encode(payload),
                        )
                    )
            cur.executemany(
                "INSERT INTO algo_validation_windows VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
                batch,
            )
            if cur.rowcount != len(batch):
                raise RuntimeError("Incomplete feature insert")
    c.commit()


def report(result, folder):
    folder.mkdir(parents=True, exist_ok=True)
    payload = encode(result)
    (folder / "results.json").write_text(payload, encoding="utf8")
    html = (ROOT / "templates/validation.html").read_text("utf8")
    (folder / "index.html").write_text(
        html.replace("__RESULTS__", payload.replace("<", r"\u003c")), encoding="utf8"
    )
    for split, stats in result["metrics"].items():
        m = stats["融合"]
        print(
            f"{split}: detected {m['detected']}/{m['positives']}, FP {m['false_alarms']}, located {m['located']}"
        )
    print(result["run_id"], folder / "index.html")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument(
        "--offline", action="store_true", help="Skip MySQL and legacy replay"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be an unsigned 32-bit integer")
    if args.offline:
        result, _ = experiment(args.seed)
    else:
        from src.db import connect
        from src.validation.replay import replay

        with connect() as c:
            legacy = replay(c)
            c.commit()
            result, data = experiment(args.seed, legacy)
            persist(c, result, data)
    report(
        result,
        args.output or ROOT / "reports" / ("offline" if args.offline else "validation"),
    )


if __name__ == "__main__":
    main()
