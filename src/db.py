import json
import os
import sys
from getpass import getpass
from pathlib import Path

import pandas as pd
import pymysql
import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config/db_config.yaml").read_text("utf8"))
DB = "battery_cloud_warning"


def connect(init=False):
    password = os.getenv("BATTERY_PASSWORD")
    if password is None:
        if not sys.stdin.isatty():
            raise RuntimeError("Set BATTERY_PASSWORD for non-interactive runs.")
        password = getpass("Local MySQL password: ")
        # Worker processes inherit the credential for this run only.
        os.environ["BATTERY_PASSWORD"] = password
    conn = pymysql.connect(
        host="127.0.0.1",
        port=CFG["port"],
        user=os.getenv("BATTERY_USER", CFG["user"]),
        password=password,
        charset="utf8mb4",
        database=None if init else DB,
    )
    if init:
        with conn.cursor() as cur:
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
    with c.cursor() as cur:
        cur.execute(sql, args or None)
        return pd.DataFrame(cur.fetchall(), columns=[col[0] for col in cur.description])


def bulk(c, table, frame):
    # Use server-compatible batched INSERT without enabling LOCAL INFILE.
    if table not in {"ods_battery_telemetry_raw", "dwd_battery_telemetry_clean"}:
        raise ValueError(table)
    fields = ",".join(frame.columns)
    values = ",".join(["%s"] * len(frame.columns))
    sql = f"INSERT INTO {table} ({fields}) VALUES ({values})"
    with c.cursor() as cur:
        for start in range(0, len(frame), 1000):
            batch = frame.iloc[start : start + 1000]
            rows = list(batch.itertuples(index=False, name=None))
            if cur.executemany(sql, rows) != len(rows):
                raise RuntimeError(f"Incomplete insert into {table}")


def record(c, run_id, stage, info, status="SUCCESS"):
    c.cursor().execute(
        "REPLACE INTO sys_pipeline_metrics(run_id,stage_name,status,precision_val,recall_val,f1_score,lead_time_hours,best_params_json) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
        (
            run_id,
            stage,
            status,
            *[info.get(k) for k in ["precision", "recall", "f1", "lead"]],
            json.dumps(info, default=lambda v: v.item(), ensure_ascii=False),
        ),
    )
    c.commit()


if __name__ == "__main__":
    connect(True).close()
