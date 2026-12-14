import os
import tempfile
from pathlib import Path
import yaml
import mysql.connector
import pandas as pd
import orjson

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config/db_config.yaml").read_text("utf8"))
DB = "battery_cloud_warning"


def connect(init=False):
    pwd = (
        os.getenv("BATTERY_PASSWORD")
        or (Path(os.environ["LOCALAPPDATA"]) / "BatteryCloudAlgo/password")
        .read_text()
        .strip()
    )
    conn = mysql.connector.connect(
        host="127.0.0.1",
        port=CFG["port"],
        user=CFG["user"],
        password=pwd,
        allow_local_infile=True,
        database=None if init else DB,
    )
    if init:
        cur = conn.cursor()
        cur.execute("SELECT VERSION()")
        version = cur.fetchone()[0]
        if int(version.split(".")[0]) < 8:
            raise RuntimeError(version)
        for sql in (ROOT / "sql/init_schema.sql").read_text().split(";"):
            if sql.strip():
                cur.execute(sql)
        cur.execute("SHOW TABLES")
        print(version, cur.fetchall())
    return conn


def read(c, sql, args=()):
    cur = c.cursor()
    cur.execute(sql, args)
    return pd.DataFrame(cur.fetchall(), columns=cur.column_names)


def bulk(c, table, frame):
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "frames.tsv"
        frame.to_csv(
            file,
            sep="\t",
            lineterminator="\n",
            index=False,
            header=False,
            float_format="%.7g",
        )
        cur = c.cursor()
        cur.execute(
            f"LOAD DATA LOCAL INFILE %s INTO TABLE {table} ({','.join(frame.columns)})",
            (file.as_posix(),),
        )
        if cur.rowcount != len(frame) or cur.warning_count:
            raise ValueError(read(c, "SHOW WARNINGS LIMIT 3"))


def record(c, run_id, stage, info, status="SUCCESS"):
    c.cursor().execute(
        "REPLACE INTO sys_pipeline_metrics(run_id,stage_name,status,precision_val,recall_val,f1_score,lead_time_hours,best_params_json) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
        (
            run_id,
            stage,
            status,
            *[info.get(k) for k in ["precision", "recall", "f1", "lead"]],
            orjson.dumps(info, option=orjson.OPT_SERIALIZE_NUMPY),
        ),
    )
    c.commit()


if __name__ == "__main__":
    connect(True).close()
