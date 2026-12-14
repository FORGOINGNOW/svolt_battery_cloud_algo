"""Add PHM tables to the existing database. Never reset original data or case reviews."""

import csv, json, itertools
from src.db import ROOT, connect, read
from src.phm.life import life, simulated


def setup(c):
    cur = c.cursor()
    for sql in (ROOT / "sql/phm.sql").read_text().split(";"):
        if sql.strip():
            cur.execute(sql)
    with (ROOT / "data/cycles.csv").open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 636:
        raise ValueError("Expected 636 NASA discharges")
    for cell, group in itertools.groupby(rows, key=lambda r: r["cell"]):
        seq = list(group)
        q = [float(r["capacity"]) for r in seq]
        sm, rul, _ = life(q)
        total = 0
        for i, row in enumerate(seq):
            total += q[i]
            cur.execute(
                "INSERT INTO phm_nasa_cycle VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) ON DUPLICATE KEY UPDATE cell=cell",
                (
                    cell,
                    i + 1,
                    q[i],
                    float(sm[i]),
                    total / 2,
                    float(row["peak_temp"]),
                    float(row["ambient"]),
                    float(row["seconds"]),
                    rul[i],
                ),
            )
    vins = read(c, "SELECT vin FROM dim_vehicle_battery ORDER BY vin").vin.tolist()
    if len(vins) != 50:
        raise ValueError("Expected 50 original VINs")
    missing = set(vins) - set(
        read(c, "SELECT vin FROM phm_daily GROUP BY vin HAVING count(*)=1825").vin
    )
    if missing:
        for vin, batch in itertools.groupby(simulated(vins), key=lambda r: r[0]):
            if vin in missing:
                cur.executemany(
                    "INSERT INTO phm_daily VALUES ("
                    + ",".join(["%s"] * 11)
                    + ") ON DUPLICATE KEY UPDATE vin=vin",
                    list(batch),
                )
    source = read(
        c,
        "SELECT * FROM algo_validation_runs WHERE protocol='window-v1.3.1' ORDER BY created_at DESC LIMIT 1",
    )
    if source.empty:
        raise ValueError("Run validate.py first")
    r = source.iloc[0]
    models = json.loads(r.config_json)["models"]
    for version, name in [
        ("1.3", "首轮冻结模型"),
        ("1.3.1", "融合"),
        ("1.3.1-static", "极化补偿"),
    ]:
        metrics = {key: val[name] for key, val in json.loads(r.metrics_json).items()}
        cur.execute(
            "INSERT INTO phm_models(version_id,source_run,params,metrics) VALUES (%s,%s,%s,%s) ON DUPLICATE KEY UPDATE version_id=version_id",
            (version, r.run_id, json.dumps(models[name]), json.dumps(metrics)),
        )
    cur.execute(
        "INSERT INTO phm_models(version_id,params,metrics) VALUES ('3.1-research',%s,%s) ON DUPLICATE KEY UPDATE metrics=VALUES(metrics)",
        (
            json.dumps(dict(lookback=32, horizon=10)),
            (ROOT / "reports/phm/research.json").read_text(),
        ),
    )
    cur.execute(
        """INSERT INTO phm_cases(source_key,vin,scenario,outcome,evidence)
        SELECT concat(run_id,'/',cohort,'/',vin),vin,scenario,outcome,evidence_json
        FROM algo_validation_cases WHERE run_id=%s AND cohort IN ('test','challenge','legacy') AND outcome <> '未报警对照'
        ON DUPLICATE KEY UPDATE revision=revision""",
        (r.run_id,),
    )
    c.commit()
    for name in ["phm_daily", "phm_nasa_cycle", "phm_models", "phm_cases"]:
        print(name, read(c, "SELECT count(*) n FROM " + name).n.iloc[0])


if __name__ == "__main__":
    with connect() as c:
        setup(c)
