from itertools import product
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import train_test_split
from .stage5_algo_models import (
    dataset,
    folds,
    fit_scores,
    decide,
    save,
    FAULTS,
    DEFAULT,
)


def evaluate(fleet, out):
    first = out[out.level > 0].sort_values("calc_time").drop_duplicates("vin")
    v = fleet.merge(first[["vin", "calc_time", "cell_id"]], on="vin", how="left")
    positive = v.fault_type.isin(FAULTS)
    alarm = v.calc_time.notna()
    hit = positive & alarm & (v.calc_time >= v.fault_inject_time)
    false = ~positive & alarm
    precision = hit.sum() / max(alarm.sum(), 1)
    recall = hit.sum() / max(positive.sum(), 1)
    fpr = false.sum() / max((~positive).sum(), 1)
    lead = (v.severe_time - v.calc_time).dt.total_seconds() / 3600
    loc = (hit & v.cell_id.eq(v.fault_cell_id)).sum() / max(alarm.sum(), 1)
    f2 = 5 * precision * recall / max(4 * precision + recall, 1e-9)
    scores = out.groupby("vin").score.max().reindex(v.vin)
    p, r, _ = precision_recall_curve(positive, scores)
    return dict(
        precision=precision,
        recall=recall,
        fpr=fpr,
        localization=loc,
        f1=2 * precision * recall / max(precision + recall, 1e-9),
        lead=lead[hit].mean(),
        utility=f2 - fpr - 0.2 * (false & v.fault_type.eq("SENSOR_DRIFT")).sum(),
        detected=int(hit.sum()),
        false_alarms=int(false.sum()),
        pr=[p.tolist(), r.tolist()],
    )


def tune(train, data):
    a, b = train_test_split(
        train, test_size=0.36, random_state=13, stratify=train.fault_type.isin(FAULTS)
    )
    validation, _ = fit_scores(data, a, b)
    trials = []
    for k, window, leaves, threshold in product(
        [3.0, 2.5, 3.5, 4.0], [2, 3], [3, 7], [0.65, 0.55, 0.7]
    ):
        params = dict(k=k, window=window, leaves=leaves, threshold=threshold)
        stats = evaluate(b, decide(validation, **params))
        trials.append((stats["utility"], stats["localization"], params))
    return max(trials, key=lambda t: t[:2])[2]


def run(c):
    fleet, data = dataset(c)
    base, optimized, configs, boosters = [], [], [], []
    for train, test in folds(fleet):
        params = tune(train, data)
        scores, models = fit_scores(data, train, test)
        base.append(decide(scores, **DEFAULT))
        optimized.append(decide(scores, **params))
        configs.append(
            dict(
                params=params,
                test=test.vin.tolist(),
                baseline=float(scores.baseline.iloc[0]),
            )
        )
        boosters.append(models[str(params["leaves"])])
    out = pd.concat(optimized)
    stats = evaluate(fleet, out)
    save(c, out)
    passed = (
        stats["recall"] >= 0.95
        and stats["fpr"] <= 0.02
        and stats["localization"] >= 0.98
    )
    return dict(
        **stats,
        passed=bool(passed),
        before=evaluate(fleet, pd.concat(base)),
        folds=configs,
        boosters=boosters
    )
