"""Transactional incremental processing with VIN-scoped checkpoints and late replay."""

import json
import hashlib
import numpy as np
from pydantic import BaseModel, Field, ConfigDict, model_validator
from typing import Annotated
from fastapi import HTTPException
from ..validation.physics import drive_features, rest_features

Vin = Annotated[str, Field(pattern=r"^[A-Z0-9_-]{1,40}$")]
V = Annotated[float, Field(ge=1.5, le=4.5)]
T = Annotated[float, Field(gt=-40, le=120)]


class Frame(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    ts: int = Field(ge=0, le=4102444800, multiple_of=10)
    current: float = Field(ge=-600, le=600)
    soc: float = Field(ge=0, le=100)
    volts: list[V] = Field(min_length=24, max_length=24)
    temps: list[T] = Field(min_length=8, max_length=8)
    balance: list[Annotated[int, Field(ge=1, le=24)]] = Field(
        default_factory=list, max_length=24
    )
    total: float | None = None

    @model_validator(mode="after")
    def consistent(self):
        if self.total is not None and abs(sum(self.volts) - self.total) >= 0.5:
            raise ValueError("Pack voltage mismatch")
        return self


class Batch(BaseModel):
    vin: Vin
    frames: list[Frame] = Field(min_length=1, max_length=2500)


def score(frames, scene):
    v = np.asarray([f["volts"] for f in frames])[None]
    t = np.asarray([f["temps"] for f in frames])
    cap = np.array([133.0])
    if scene == "DRIVING":
        i = np.array([[f["current"] for f in frames]])
        acc, r = drive_features(
            v, i, t[0].mean(keepdims=True), np.array([frames[0]["soc"] / 100]), cap
        )
        z = (r[0] - np.median(r)) / max(r.std(), 0.01)
        evidence = np.minimum(acc[0] / 40, np.maximum(z, 0) / 3)
        j = int(evidence.argmax())
        detail = dict(cusum=float(acc[0, j]), r0=float(r[0, j]), z=float(z[j]))
    else:
        h = np.array([(f["ts"] - frames[0]["ts"]) / 3600 for f in frames])
        mask = np.zeros((1, 24), dtype=bool)
        for f in frames:
            for k in f["balance"]:
                mask[0, k - 1] = True
        slope, leak, _, valid = rest_features(v, t.mean(1)[None], h, cap, mask)
        evidence = np.nan_to_num(leak[0]) / 80
        j = int(evidence.argmax())
        detail = dict(
            slope=float(slope[0, j]),
            leak_ma=float(leak[0, j]) if valid[0, j] else None,
            unavailable=int((~valid).sum()),
        )
    peak = float(evidence[j])
    return int(np.digitize(peak, [1, 1.5, 2.5])), j + 1, detail


def advance(ctx, f):
    i = f["current"]
    mode = "REST" if abs(i) < 0.5 else "DRIVING" if i > 2 else "OTHER"
    if ctx.get("mode") != mode or f["ts"] - ctx.get("ts", -10) != 10:
        ctx.update(mode=mode, frames=[], n=0, balanced=[])
    ctx["ts"] = f["ts"]
    ctx["n"] += 1
    if mode == "OTHER":
        return
    if mode == "REST":
        ctx["balanced"] = sorted(set(ctx["balanced"]) | set(f["balance"]))
        if (ctx["n"] - 1) % 18:
            return
        f = {**f, "balance": ctx["balanced"]}
        ctx["balanced"] = []
    frames = ctx["frames"]
    frames.append(f)
    if mode == "REST":
        del frames[:-121]
        if len(frames) < 41:
            return
    elif len(frames) < 90:
        return
    level, cell, detail = score(frames, mode)
    if mode == "DRIVING":
        ctx["frames"] = []
    prev = ctx.get("level", 0)
    ctx["detail"] = detail
    if level == 0 and prev:
        ctx["clear"] = ctx.get("clear", 0) + 1
        if ctx["clear"] < 2:
            return
    else:
        ctx["clear"] = 0
    if level == prev and (not level or ctx.get("cell") == cell):
        return
    ctx.update(level=level, cell=cell if level else 0)
    return dict(
        ts=f["ts"],
        level=level,
        cell=ctx["cell"],
        scene=mode,
        detail=detail,
        previous=prev,
    )


def ingest(c, batch):
    vin = batch.vin
    cur = c.cursor()
    cur.execute(
        "INSERT INTO phm_stream(vin,context_json) VALUES (%s,'{}') ON DUPLICATE KEY UPDATE vin=vin",
        (vin,),
    )
    cur.execute(
        "SELECT last_ts,context_json FROM phm_stream WHERE vin=%s FOR UPDATE", (vin,)
    )
    last, raw = cur.fetchone()
    ctx = json.loads(raw)
    unique = {}
    for frame in batch.frames:
        row = frame.model_dump()
        row["balance"] = sorted(set(row["balance"]))
        # MySQL JSON may round the last bit of floats. Compare canonical payloads.
        row["_digest"] = hashlib.sha256(
            json.dumps(row, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        if unique.setdefault(frame.ts, row) != row:
            raise HTTPException(409, "Conflicting timestamp")
    cur.execute(
        "SELECT ts,frame_json FROM phm_frames WHERE vin=%s AND ts IN ("
        + ",".join(["%s"] * len(unique))
        + ")",
        [vin, *unique],
    )
    for ts, stored in cur.fetchall():
        if unique.pop(ts)["_digest"] != json.loads(stored)["_digest"]:
            raise HTTPException(409, "Existing frame differs")
    if not unique:
        return dict(
            accepted=0,
            duplicates=len(batch.frames),
            replayed=False,
            events=[],
            last_ts=last,
        )
    late = last is not None and min(unique) < last
    if late and last - min(unique) > 86400:
        raise HTTPException(409, "Older than 24 h replay limit")
    cur.executemany(
        "INSERT INTO phm_frames VALUES (%s,%s,%s)",
        [(vin, k, json.dumps(f)) for k, f in unique.items()],
    )
    if late:
        cur.execute(
            "SELECT ts,context_json FROM phm_checkpoints WHERE vin=%s AND ts<%s ORDER BY ts DESC LIMIT 1",
            (vin, min(unique)),
        )
        snapshot = cur.fetchone()
        start, raw = snapshot or (-1, "{}")
        ctx = json.loads(raw)
        cur.execute("DELETE FROM phm_checkpoints WHERE vin=%s AND ts>%s", (vin, start))
        cur.execute(
            "DELETE FROM phm_events WHERE vin=%s AND ts>=%s", (vin, min(unique))
        )
        cur.execute(
            """UPDATE phm_cases SET state='SUPERSEDED',revision=revision+1
          WHERE vin=%s AND scenario='STREAM' AND CAST(evidence->>'$.ts' AS UNSIGNED)>=%s AND state<>'SUPERSEDED'""",
            (vin, min(unique)),
        )
        cur.execute(
            "SELECT frame_json FROM phm_frames WHERE vin=%s AND ts>%s ORDER BY ts",
            (vin, start),
        )
        frames = [json.loads(r[0]) for r in cur.fetchall()]
    else:
        frames = [unique[k] for k in sorted(unique)]
    min_ts = min(unique)
    events = []
    for frame in frames:
        event = advance(ctx, frame)
        ctx["seen"] = ctx.get("seen", 0) + 1
        if ctx["seen"] % 720 == 0:
            cur.execute(
                "INSERT INTO phm_checkpoints VALUES (%s,%s,%s)",
                (vin, frame["ts"], json.dumps(ctx)),
            )
        if event and frame["ts"] >= min_ts:
            events.append(event)
            cur.execute(
                "INSERT INTO phm_events VALUES (%s,%s,%s,%s,%s,%s)",
                (
                    vin,
                    event["ts"],
                    event["level"],
                    event["cell"],
                    event["scene"],
                    json.dumps(event["detail"]),
                ),
            )
            if event["level"]:
                cur.execute(
                    """INSERT INTO phm_cases(source_key,vin,scenario,outcome,evidence)
                  VALUES (%s,%s,'STREAM','在线预警',%s) ON DUPLICATE KEY UPDATE
                  state='OPEN',evidence=VALUES(evidence),revision=revision+1""",
                    (f"stream/{vin}/{event['ts']}", vin, json.dumps(event)),
                )
    cur.execute(
        "UPDATE phm_stream SET last_ts=%s,context_json=%s WHERE vin=%s",
        (ctx["ts"], json.dumps(ctx), vin),
    )
    return dict(
        accepted=len(unique),
        duplicates=len(batch.frames) - len(unique),
        replayed=late,
        events=events,
        last_ts=ctx["ts"],
        level=ctx.get("level", 0),
        evidence=ctx.get("detail"),
    )
