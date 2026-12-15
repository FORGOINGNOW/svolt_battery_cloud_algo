"""Local PHM console. All modifying requests are transaction-scoped."""

import json
from typing import Literal
import numpy as np
from fastapi import FastAPI, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, Field
from src.db import ROOT, connect
from src.phm.life import reference_rul
from src.phm.stream import Batch, ingest, score, Vin
from src.validation.evaluation import predict
from src.validation.benchmark import summarize
from src.validation.deficit import risk
from src.validation.simulation import KINDS

app = FastAPI(
    title="电池健康与预警工作台", version="3.2.0", docs_url=None, redoc_url=None
)
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"]
)
P = "/api/v1"


@app.middleware("http")
async def same_origin(request: Request, call_next):
    origin = request.headers.get("origin")
    if request.method == "POST" and (
        (origin and origin != str(request.base_url).rstrip("/"))
        or request.headers.get("content-type", "").split(";")[0] != "application/json"
    ):
        return JSONResponse({"detail": "Same-origin JSON required"}, 403)
    return await call_next(request)


def db():
    with connect() as c:
        try:
            yield c
            c.commit()
        except Exception:
            c.rollback()
            raise


def rows(c, sql, args=()):
    with c.cursor() as cur:
        cur.execute(sql, args or None)
        keys = [col[0] for col in cur.description]
        return [dict(zip(keys, r)) for r in cur.fetchall()]


def one(c, sql, args=()):
    records = rows(c, sql, args)
    if not records:
        raise HTTPException(404, "未找到记录")
    return records[0]


@app.get(P + "/overview")
def overview(c=Depends(db)):
    fleet = rows(
        c,
        """SELECT d.vin,d.soh,d.ambient,MAX(w.risk_level) risk,MAX(w.anomaly_score) score,
        SUM(w.risk_level>0) alarms,MIN(IF(w.risk_level>0,w.warn_time,NULL)) first_alarm
        FROM dim_vehicle_battery d JOIN ads_warning_results w ON d.vin=w.vin
        GROUP BY d.vin ORDER BY risk DESC,score DESC""",
    )
    days = rows(
        c,
        """SELECT DATE(warn_time) day,COUNT(DISTINCT vin) vehicles,COUNT(*) alerts
                  FROM ads_warning_results WHERE risk_level>0 GROUP BY day ORDER BY day""",
    )
    stream = rows(
        c,
        "SELECT vin,last_ts,context_json->>'$.level' risk FROM phm_stream ORDER BY updated DESC LIMIT 50",
    )
    return dict(
        fleet=fleet,
        days=days,
        stream=stream,
        queue=rows(c, "SELECT state,COUNT(*) n FROM phm_cases GROUP BY state"),
    )


@app.get(P + "/warnings")
def warnings(vin: str = "", minimum: int = Query(1, ge=0, le=3), c=Depends(db)):
    return rows(
        c,
        "SELECT * FROM ads_warning_results WHERE risk_level>=%s AND (vin=%s OR %s='') ORDER BY warn_time DESC,vin",
        (minimum, vin, vin),
    )


@app.get(P + "/vehicles/{vin}/health")
def vehicle(vin: Vin, c=Depends(db)):
    car = one(
        c,
        "SELECT vin,soh,ambient,cell_type,rated_capacity_ah FROM dim_vehicle_battery WHERE vin=%s",
        (vin,),
    )
    car["warnings"] = warnings(vin, 1, c)
    car["segments"] = rows(
        c,
        "SELECT segment_id,scene_type,start_time,end_time FROM dws_scene_segments WHERE vin=%s ORDER BY start_time",
        (vin,),
    )
    return car


@app.get(P + "/segments/{key}")
def segment(key: int, c=Depends(db)):
    r = one(c, "SELECT * FROM dws_scene_segments WHERE segment_id=%s", (key,))
    stride = max(1, r["duration_sec"] // 1800)
    samples = rows(
        c,
        """SELECT collect_time t,soc,total_current amps,cell_voltages v,probe_temps temp,delta_v dv
        FROM dwd_battery_telemetry_clean WHERE vin=%s AND collect_time BETWEEN %s AND %s
        AND MOD(TIMESTAMPDIFF(SECOND,%s,collect_time),%s)=0 ORDER BY collect_time""",
        (r["vin"], r["start_time"], r["end_time"], r["start_time"], stride * 10),
    )
    for s in samples:
        for k in ["v", "temp"]:
            s[k] = json.loads(s[k])
    return samples


@app.get(P + "/cases")
def cases(c=Depends(db)):
    return rows(
        c,
        """SELECT id,vin,scenario,outcome,state,revision,updated FROM phm_cases
        ORDER BY FIELD(outcome,'漏检','误报','在线预警','正确定位'),id""",
    )


@app.get(P + "/cases/{key}")
def detail(key: int, c=Depends(db)):
    case = one(c, "SELECT * FROM phm_cases WHERE id=%s", (key,))
    case["evidence"] = json.loads(case["evidence"])
    case["history"] = rows(
        c, "SELECT * FROM phm_reviews WHERE case_id=%s ORDER BY revision DESC", (key,)
    )
    case["similar"] = rows(
        c,
        "SELECT id,vin,outcome FROM phm_cases WHERE scenario=%s AND id<>%s ORDER BY (outcome=%s) DESC,id LIMIT 4",
        (case["scenario"], key, case["outcome"]),
    )
    return case


class Review(BaseModel):
    revision: int = Field(ge=0)
    verdict: Literal["WATCH", "CONFIRMED", "FALSE_ALARM", "MISSED", "CLOSED", "OPEN"]
    reviewer: str = Field(min_length=1, max_length=48, pattern=r"\S")
    note: str = Field(min_length=1, max_length=1000, pattern=r"\S")


@app.post(P + "/cases/{key}/review")
def review(key: int, r: Review, c=Depends(db)):
    row = one(c, "SELECT revision,state FROM phm_cases WHERE id=%s FOR UPDATE", (key,))
    allowed = {
        "OPEN": ["WATCH", "CONFIRMED", "FALSE_ALARM", "MISSED"],
        "WATCH": ["CONFIRMED", "FALSE_ALARM", "MISSED", "OPEN"],
        "CONFIRMED": ["CLOSED", "OPEN"],
        "FALSE_ALARM": ["CLOSED", "OPEN"],
        "MISSED": ["CLOSED", "OPEN"],
        "CLOSED": ["OPEN"],
    }
    if row["revision"] != r.revision or r.verdict not in allowed.get(row["state"], []):
        raise HTTPException(409, "版本已变化或状态不可转换，请刷新")
    cur = c.cursor()
    cur.execute(
        "INSERT INTO phm_reviews(case_id,revision,reviewer,verdict,note) VALUES (%s,%s,%s,%s,%s)",
        (key, r.revision + 1, r.reviewer, r.verdict, r.note),
    )
    cur.execute(
        "UPDATE phm_cases SET state=%s,revision=revision+1 WHERE id=%s",
        (r.verdict, key),
    )
    return detail(key, c)


@app.get(P + "/life")
def life(c=Depends(db)):
    daily = rows(
        c,
        """SELECT vin,MAX(efc) efc,MIN(soh) soh,MAX(throughput_ah) throughput,
      AVG(fast_charge) fast,SUM(hot_hours) hot,SUM(high_soc_hours) high_soc,MAX(IF(day_no=1825,rul_days,NULL)) rul
      FROM phm_daily GROUP BY vin ORDER BY soh""",
    )
    cycles = rows(c, "SELECT * FROM phm_nasa_cycle ORDER BY cell,cycle_no")
    series = {}
    for r in cycles:
        series.setdefault(r["cell"], []).append(r["capacity"])
    for cell, q in series.items():
        estimates = reference_rul(q, [w for k, w in series.items() if k != cell])
        for r in cycles:
            if r["cell"] == cell:
                r["aligned"] = (
                    0
                    if r["rul_cycles"] == 0
                    else (
                        float(estimates[r["cycle_no"] - 1])
                        if r["cycle_no"] >= 5
                        else None
                    )
                )
    return dict(fleet=daily, cycles=cycles)


@app.get(P + "/telemetry/{vin}")
def online(vin: Vin, c=Depends(db)):
    state = one(c, "SELECT last_ts,context_json FROM phm_stream WHERE vin=%s", (vin,))
    ctx = json.loads(state["context_json"])
    events = rows(
        c,
        "SELECT ts,level_no,cell_no,scene,detail FROM phm_events WHERE vin=%s ORDER BY ts DESC LIMIT 100",
        (vin,),
    )
    for e in events:
        e["detail"] = json.loads(e["detail"])
    return dict(
        vin=vin,
        last_ts=state["last_ts"],
        level=ctx.get("level", 0),
        scene=ctx["mode"],
        frames=ctx["seen"],
        events=events,
    )


@app.get(P + "/life/{vin}")
def daily(vin: Vin, c=Depends(db)):
    return rows(
        c,
        "SELECT * FROM phm_daily WHERE vin=%s AND (MOD(day_no,14)=1 OR day_no=1825) ORDER BY day_no",
        (vin,),
    )


@app.get(P + "/models/version")
def versions(c=Depends(db)):
    models = rows(c, "SELECT * FROM phm_models ORDER BY version_id")
    for row in models:
        for field in ["params", "metrics"]:
            row[field] = json.loads(row[field])
    return models


class Replay(BaseModel):
    version: Literal["1.3", "1.3.1", "1.3.1-static", "3.2"]
    cohort: Literal[
        "validation", "test", "challenge", "legacy", "verification", "blind"
    ]
    cutoff: float | None = Field(default=None, gt=0, lt=1)


@app.post(P + "/backtest")
def backtest(r: Replay, c=Depends(db)):
    model = one(
        c, "SELECT params,source_run FROM phm_models WHERE version_id=%s", (r.version,)
    )
    params = json.loads(model["params"])
    threshold = r.cutoff if r.cutoff is not None else params["threshold"]
    data = rows(
        c,
        """SELECT vin,scenario,truth_cell,onset_day,day_no,features_json FROM algo_validation_windows
                 WHERE run_id=%s AND cohort=%s ORDER BY vin,day_no""",
        (model["source_run"], r.cohort),
    )
    fleet = [a for a in data if a["day_no"] == 1]
    if not fleet:
        raise HTTPException(404, "无回测数据")
    x = np.array([json.loads(a["features_json"])["x"] for a in data]).reshape(
        len(fleet), -1, 24, 10 if r.version == "3.2" else 8
    )
    meta = dict(
        kind=np.array([KINDS.index(a["scenario"]) for a in fleet]),
        cell=np.array([(a["truth_cell"] or 0) - 1 for a in fleet]),
        onset=np.array([(a["onset_day"] or 1) - 1 for a in fleet]),
    )
    scores = risk(x) if r.version == "3.2" else predict(params, x)[0]
    metrics, day, cell, status = summarize(meta, scores, threshold)
    metrics["failures"] = [
        dict(
            vin=a["vin"],
            status=str(status[i]),
            day=int(day[i] + 1),
            candidate=int(cell[i] + 1),
        )
        for i, a in enumerate(fleet)
        if status[i] not in ("正确定位", "未报警对照")
    ]
    # Human adjudication never modifies the benchmark truth. Evaluate a separate
    # reviewed subset against the candidate threshold and retain the review IDs.
    decisions = rows(
        c,
        """SELECT a.id,a.vin,r.verdict,r.revision FROM phm_cases a
         JOIN phm_reviews r ON a.id=r.case_id
         WHERE a.source_key LIKE %s AND a.state IN ('CONFIRMED','MISSED','FALSE_ALARM','CLOSED')
         AND r.verdict IN ('CONFIRMED','MISSED','FALSE_ALARM')
         ORDER BY r.revision""",
        (params.get("case_run", model["source_run"]) + "/" + r.cohort + "/%",),
    )
    latest = {a["vin"]: a for a in decisions}
    feedback = []
    for i, a in enumerate(fleet):
        if a["vin"] in latest:
            entry = latest[a["vin"]]
            entry["alarm"] = bool(scores[i].max() >= threshold)
            entry["agrees"] = entry["alarm"] == (entry["verdict"] != "FALSE_ALARM")
            feedback.append(entry)
    metrics["reviewed"] = feedback
    c.cursor().execute(
        "INSERT INTO phm_backtests(version_id,cohort,cutoff,metrics) VALUES (%s,%s,%s,%s)",
        (r.version, r.cohort, threshold, json.dumps(metrics)),
    )
    return metrics


@app.get(P + "/backtests")
def history(c=Depends(db)):
    return rows(
        c,
        "SELECT id,version_id,cohort,cutoff,metrics->>'$.recall' recall, metrics->>'$.fpr' fpr,created FROM phm_backtests ORDER BY id DESC LIMIT 20",
    )


@app.post(P + "/telemetry")
def telemetry(batch: Batch, c=Depends(db)):
    return ingest(c, batch)


@app.post(P + "/detect/{mode}")
def detect(mode: Literal["isc", "self-discharge"], batch: Batch):
    seq = [f.model_dump() for f in batch.frames]
    drive = mode == "isc"
    if (
        len(seq) < (90 if drive else 721)
        or any(b["ts"] - a["ts"] != 10 for a, b in zip(seq, seq[1:]))
        or any((f["current"] <= 2 if drive else abs(f["current"]) >= 0.5) for f in seq)
    ):
        raise HTTPException(422, "需要连续 10 秒采样的完整行车或静置窗口")
    if drive:
        seq = seq[-90:]
    else:
        flags = sorted({j for f in seq for j in f["balance"]})
        seq = seq[::-18][:121][::-1]
        seq[0]["balance"] = flags
    level, cell, evidence = score(seq, "DRIVING" if drive else "REST")
    return dict(level=level, cell=cell if level else 0, evidence=evidence)


@app.get("/challenge", include_in_schema=False)
def challenge_report():
    return FileResponse(ROOT / "reports/challenge/index.html")


@app.get("/docs", include_in_schema=False)
def docs():
    return get_swagger_ui_html(
        openapi_url="/openapi.json",
        title="PHM API",
        swagger_js_url="/ui/vendor/swagger.js",
        swagger_css_url="/ui/vendor/swagger.css",
        swagger_favicon_url="data:,",
        swagger_ui_parameters={"validatorUrl": None},
    )


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "frontend/index.html")


app.mount("/ui", StaticFiles(directory=ROOT / "frontend"), name="ui")
if __name__ == "__main__":
    import uvicorn

    with connect() as c:
        c.ping()
    uvicorn.run(app, host="127.0.0.1", port=8310, access_log=False)
