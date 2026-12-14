"""Frozen evaluation protocol for PHM 3.2. Generation is unchanged from 1.3.1."""

import numpy as np
from .simulation import simulate, KINDS
from .deficit import enrich, indicators, risk, calibrate
from .evaluation import evaluate, predict

DEVELOPMENT = tuple(range(32001, 32005))
VALIDATION = tuple(range(32101, 32107))
BLIND = tuple(range(33001, 33011))
REGRESSION = 20261215


def sample(split, seed):
    return enrich(lambda observer: simulate(split, seed, observe=observer))


def combine(groups):
    meta, x, v = zip(*groups)
    return (
        {k: np.concatenate([m[k] for m in meta]) for k in meta[0]},
        np.concatenate(x),
        np.concatenate(v),
    )


def challenge(seeds):
    return combine([sample("challenge", s) for s in seeds])


def calibration():
    meta, x, _ = challenge(DEVELOPMENT)
    cutoff = calibrate(meta, risk(x))
    return dict(
        version="3.2",
        threshold=cutoff,
        development=list(DEVELOPMENT),
        validation=list(VALIDATION),
        blind=list(BLIND),
        regression=REGRESSION,
    )


def summarize(meta, score, cutoff):
    m, d, j, status = evaluate(meta, score, cutoff, True)
    m["by_kind"] = {}
    for k, label in enumerate(KINDS):
        idx = meta["kind"] == k
        if not idx.any():
            continue
        count = int(idx.sum())
        alarms = int(np.sum(idx & (score.max((1, 2)) >= cutoff)))
        hits = int(np.sum(idx & np.isin(status, ["正确定位", "定位错误"])))
        m["by_kind"][label] = dict(
            n=count,
            alarms=alarms,
            hits=hits,
            located=int(np.sum(idx & (status == "正确定位"))),
        )
    m["pass"] = m["recall"] >= 0.95 and m["fpr"] <= 0.02
    return m, d, j, status


def compare(group, reference, model):
    meta, x, valid = group
    old = predict(reference, x)[0]
    new = risk(x)
    base, _, _, old_status = summarize(meta, old, reference["threshold"])
    stats, day, cell, status = summarize(meta, new, model["threshold"])
    a, p = indicators(x)
    rows = []
    for i, vin in enumerate(meta["vin"]):
        k = int(meta["kind"][i])
        d, j = int(day[i]), int(cell[i])
        rows.append(
            dict(
                vin=str(vin),
                kind=KINDS[k],
                status=str(status[i]),
                previous=str(old_status[i]),
                day=d + 1,
                candidate=j + 1,
                truth=int(meta["cell"][i] + 1) if k >= 5 else None,
                onset=int(meta["onset"][i] + 1) if k >= 5 else None,
                score=float(new[i, d, j]),
                alarm=bool(new[i, d, j] >= model["threshold"]),
                trajectory=new[i].max(1).tolist(),
                deficit=x[i, :, j, 8].tolist(),
                acceleration=float(a[i, d, j]),
                persistent=float(p[i, d, j]),
                noise=float(x[i, d, j, 9]),
                leak_valid=bool(valid[i, d, j]),
            )
        )
    return {"1.3.1": base, "3.2": stats}, rows
