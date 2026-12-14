import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from pyod.models.copod import COPOD
from pyod.models.iforest import IForest
from sklearn.model_selection import StratifiedKFold
from .db import read, CFG

FAULTS = ["ISC_MILD", "ISC_SEVERE", "SELF_DISCHARGE"]
COLS = [
    "r0_est_max",
    "r0_zscore",
    "dv_dt_slope",
    "voltage_corr_min",
    "shannon_entropy_v",
    "temp_rise_rate_max",
    "static_dv_dt",
    "delta_soc_leak",
    "post_rest_delta_v",
    "ocv_residual_max",
    "end_lag",
    "slope_z",
]
DEFAULT = dict(k=3.0, window=2, leaves=7, threshold=0.65)


def dataset(c):
    fleet = read(c, "SELECT * FROM dim_vehicle_battery ORDER BY vin")
    x = read(c, "SELECT * FROM ads_battery_features ORDER BY vin,calc_time")
    return fleet, x


def folds(fleet):
    cv = StratifiedKFold(2, shuffle=True, random_state=CFG["seed"])
    for train, test in cv.split(fleet, fleet.fault_type):
        yield fleet.iloc[train], fleet.iloc[test]


def fit_scores(data, train, test):
    # Only training VINs supply supervision. No cell number or VIN in ML inputs.
    learn = data[data.vin.isin(train.vin)].merge(train, on="vin")
    valid = data[data.vin.isin(test.vin)].copy()
    y = learn.fault_type.isin(FAULTS) & (learn.calc_time >= learn.fault_inject_time)
    healthy = learn.loc[~y & learn.scene_type.eq("DRIVING"), "r0_est_max"]
    q1, q3 = healthy.quantile([0.25, 0.75])
    valid["baseline"] = max(0.5, q3 + 1.5 * (q3 - q1))
    x = learn[COLS]
    z = valid[COLS]
    probs = []
    for model in [COPOD(), IForest(n_estimators=100, random_state=42, n_jobs=1)]:
        model.fit(x.to_numpy())
        probs.append(model.predict_proba(z.to_numpy())[:, 1])
    valid["unsup"] = np.mean(probs, axis=0)
    models = {}
    for leaves in [3, 7]:
        model = LGBMClassifier(
            n_estimators=60,
            num_leaves=leaves,
            min_child_samples=8,
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
            verbosity=-1,
        )
        model.fit(x, y)
        valid[f"ml{leaves}"] = model.predict_proba(z)[:, 1]
        models[str(leaves)] = model.booster_.model_to_string()
    return valid, models


def decide(x, k, window, leaves, threshold):
    x = x.copy()
    rest = x.scene_type.eq("STATIC_REST")
    isc = x.scene_type.eq("DRIVING") & (x.r0_zscore > k) & (x.r0_est_max > x.baseline)
    leak = (x.delta_soc_leak > 80) & (x.slope_z < -k) & (x.post_rest_delta_v > 1)
    consistent = leak.copy() & rest
    for offset in range(1, window):
        prior = x[rest].groupby("vin").cell_id.shift(offset)
        prior_hit = (
            leak[rest].groupby(x.loc[rest, "vin"]).shift(offset, fill_value=False)
        )
        consistent.loc[rest] &= prior.eq(x.loc[rest, "cell_id"]) & prior_hit
    x["p_rule"] = np.select([isc | consistent, leak & rest], [1.0, 0.2], 0.0)
    x["p_lgbm"] = x[f"ml{leaves}"]
    x["score"] = 0.5 * x.p_rule + 0.5 * (0.25 * x.unsup + 0.75 * x.p_lgbm)
    x["level"] = np.digitize(x.score, [threshold, 0.8, 0.92])
    return x


def save(c, x):
    cur = c.cursor()
    cur.execute("DELETE FROM ads_warning_results")
    rows = []
    for r in x.itertuples():
        rest = r.scene_type == "STATIC_REST"
        algo = "SELF_DISCHARGE_ALGO" if rest else "ISC_ALGO"
        why = (
            f"压降 {-r.static_dv_dt:.3f} mV/h，估计漏电 {r.delta_soc_leak:.1f} mA，Z={r.slope_z:.2f}"
            if rest
            else f"R0={r.r0_est_max:.3f} mΩ，Z={r.r0_zscore:.2f}"
        )
        reason = (
            f"电芯 #{r.cell_id:02}，{why}"
            if r.level
            else f"{r.scene_type} 未达到融合预警阈值"
        )
        rows.append(
            (
                r.vin,
                r.calc_time.to_pydatetime(),
                algo,
                int(r.level),
                int(r.cell_id) if r.level else 0,
                float(r.score),
                reason,
                float(r.p_rule),
                float(r.unsup),
                float(r.p_lgbm),
            )
        )
    cur.executemany(
        "INSERT INTO ads_warning_results VALUES(NULL," + ",".join(["%s"] * 10) + ")",
        rows,
    )
    assert len(rows) == int(
        read(c, "SELECT count(*) n FROM ads_battery_features").n.iloc[0]
    )


def run(c):
    fleet, data = dataset(c)
    out = pd.concat(
        [decide(fit_scores(data, tr, te)[0], **DEFAULT) for tr, te in folds(fleet)]
    )
    save(c, out)
    return dict(
        params=DEFAULT,
        alerts=int((out.level > 0).sum()),
        features=COLS,
        unsupervised=dict(COPOD={}, IForest=dict(n_estimators=100, random_state=42)),
    )
