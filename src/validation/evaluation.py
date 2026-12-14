"""Selection sees only the validation set. All reported alarms are causal."""

import math
import numpy as np
from .simulation import FEATURES, KINDS

VARIANTS = {
    "压差": [0],
    "内阻": [1],
    "EKF + CUSUM": [2],
    "固定窗口": [3],
    "极化补偿": [4, 5],
    "去除动态特征": [4, 5, 6],
    "去除静置特征": [0, 1, 2, 6, 7],
    "融合": [0, 1, 2, 4, 5, 6, 7],
}


def fit(meta, x, cols):
    # Positive samples are the injected cell after onset, not its healthy neighbours.
    n, days, cells, _ = x.shape
    active = (meta["kind"] >= 5)[:, None] & (np.arange(days) >= meta["onset"][:, None])
    y = (
        (active[:, :, None] & (meta["cell"][:, None, None] == np.arange(cells)))
        .ravel()
        .astype(float)
    )
    a = x[..., cols].reshape(-1, len(cols))
    mean = a.mean(0)
    scale = np.maximum(a.std(0), 1e-8)
    z = np.column_stack([np.ones(len(a)), np.clip((a - mean) / scale, -8, 8)])
    weights = np.where(y == 1, 0.5 / y.sum(), 0.5 / (len(y) - y.sum()))
    beta = np.zeros(z.shape[1])
    penalty = np.diag([0] + [0.002] * len(cols))
    # Regularised logistic regression via Newton updates.
    for _ in range(30):
        p = sigmoid(z @ beta)
        grad = z.T @ (weights * (p - y)) + penalty @ beta
        hess = z.T @ ((weights * p * (1 - p))[:, None] * z) + penalty
        step = np.linalg.solve(hess, grad)
        beta -= step
        if np.linalg.norm(step) < 1e-7:
            break
    return dict(
        columns=cols,
        mean=mean.tolist(),
        scale=scale.tolist(),
        beta=beta.tolist(),
        background=z[:, 1:].mean(0).tolist(),
    )


def sigmoid(a):
    return 1 / (1 + np.exp(-np.clip(a, -60, 60)))


def predict(model, x):
    """Exact interventional SHAP on the log-odds of the clipped linear model."""
    z = np.clip((x[..., model["columns"]] - model["mean"]) / model["scale"], -8, 8)
    w = np.asarray(model["beta"][1:])
    base = model["beta"][0] + np.dot(model["background"], w)
    phi = (z - model["background"]) * w
    return sigmoid(base + phi.sum(-1)), float(base), phi


def average_precision(y, scores):
    order = np.argsort(-scores)
    end = np.r_[scores[order][1:] != scores[order][:-1], True]
    tp = np.cumsum(y[order])[end]
    precision = tp / np.arange(1, len(y) + 1)[end]
    return float(np.sum(precision * np.diff(np.r_[0, tp])) / max(1, tp[-1]))


def wilson(k, n):
    if not n:
        return [None, None]
    z = 1.96
    mid = (k + z * z / 2) / (n + z * z)
    half = z * math.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return [max(0.0, mid - half), min(1.0, mid + half)]


def evaluate(meta, score, threshold, detail=False):
    peak = score.max(2)
    positive = meta["kind"] >= 5
    crossing = peak >= threshold
    alarm = crossing.any(1)
    day = np.where(alarm, crossing.argmax(1), peak.argmax(1))
    idx = np.arange(len(day))
    cell = score[idx, day].argmax(1)
    hit = alarm & positive & (day >= meta["onset"])
    fp = alarm & ~positive
    located = hit & (cell == meta["cell"])
    recall = hit.sum() / max(1, positive.sum())
    precision = hit.sum() / max(1, alarm.sum())
    fpr = fp.sum() / max(1, (~positive).sum())
    f2 = 5 * precision * recall / max(1e-12, 4 * precision + recall)
    stats = dict(
        recall=float(recall),
        precision=float(precision),
        fpr=float(fpr),
        localization=float(located.sum() / max(1, alarm.sum())),
        f2=float(f2),
    )
    if not detail:
        return stats
    delay = (day - meta["onset"])[hit]
    stats.update(
        vehicles=len(day),
        positives=int(positive.sum()),
        detected=int(hit.sum()),
        false_alarms=int(fp.sum()),
        early=int((alarm & positive & ~hit).sum()),
        located=int(located.sum()),
        ap=average_precision(positive, peak.max(1)),
        recall_ci=wilson(int(hit.sum()), int(positive.sum())),
        fpr_ci=wilson(int(fp.sum()), int((~positive).sum())),
        p90_days=float(np.percentile(delay, 90)) if len(delay) else None,
        repeat=int(crossing.sum() - alarm.sum()),
        per_1000_days=float(1000 * crossing.mean()),
        threshold=float(threshold),
    )
    status = np.select(
        [fp, alarm & positive & ~hit, ~alarm & positive, located, hit],
        ["误报", "注入前首报", "漏检", "正确定位", "定位错误"],
        "未报警对照",
    )
    return stats, day, cell, status


def select(meta, score):
    # Optimize validation event metrics. Use a logit midpoint between
    # adjacent crossing scores instead of thresholding at a positive's peak.
    peaks = np.unique(score.max(axis=2))
    z = np.log(np.clip(peaks, 1e-15, 1) / np.clip(1 - peaks, 1e-15, 1))
    grid = sigmoid((z[1:] + z[:-1]) / 2)
    choices = []
    for threshold in np.unique(np.r_[0.5, grid]):
        s = evaluate(meta, score, threshold)
        choices.append(
            (
                s["f2"] - s["fpr"],
                -s["fpr"],
                s["localization"],
                -abs(float(threshold) - 0.5),
                float(threshold),
            )
        )
    return max(choices)[-1]


def cases(meta, x, valid, model, pred, threshold):
    score, base, phi = pred
    stats, day, cell, status = evaluate(meta, score, threshold, True)
    rows = []
    for i, vin in enumerate(meta["vin"]):
        d, j = day[i], cell[i]
        kind = int(meta["kind"][i])
        alarm = bool(score[i, d, j] >= threshold)
        values = x[i, d, j].tolist()
        if not valid[i, d, j]:
            values[5] = None
        rows.append(
            dict(
                vin=str(vin),
                kind=KINDS[kind],
                truth=int(meta["cell"][i] + 1) if kind >= 5 else None,
                onset=int(meta["onset"][i] + 1) if kind >= 5 else None,
                day=int(d + 1),
                candidate=int(j + 1),
                alarm=alarm,
                status=str(status[i]),
                score=float(score[i, d, j]),
                base=base,
                evidence=dict(zip(FEATURES, values)),
                shap={
                    FEATURES[k]: float(v)
                    for k, v in zip(model["columns"], phi[i, d, j])
                },
                trajectory=score[i].max(1).tolist(),
            )
        )
    return stats, rows
