import numpy as np
import pandas as pd
import orjson
from .db import CFG, read, bulk, connect
from concurrent.futures import ProcessPoolExecutor
from .stage1_data_simulator import encode


def unpack(series):
    return np.asarray(orjson.loads("[" + ",".join(series) + "]"), dtype=float)


def repair(a, bounds, times, sentinel=None):
    bad = (a < bounds[0]) | (a > bounds[1]) | ~np.isfinite(a)
    if sentinel is not None:
        bad |= a == sentinel
    a[bad] = np.nan
    for col in np.flatnonzero(bad.any(axis=0)):
        mask = bad[:, col]
        knots = np.flatnonzero(~mask)
        if not len(knots):
            continue
        idx = np.flatnonzero(mask)
        k = np.searchsorted(knots, idx)
        left = knots[np.maximum(0, k - 1)]
        right = knots[np.minimum(k, len(knots) - 1)]
        fix = idx[(k > 0) & (k < len(knots)) & (times[right] - times[left] <= 40)]
        a[fix, col] = np.interp(times[fix], times[knots], a[knots, col])
    return bad.sum(1)


def clean(df):
    df = (
        df.sort_values("collect_time", kind="stable")
        .drop_duplicates("collect_time")
        .copy()
    )
    times = (df.collect_time - df.collect_time.iloc[0]).dt.total_seconds().to_numpy()
    v, t = unpack(df.cell_voltages), unpack(df.probe_temps)
    nv = repair(v, CFG["voltage"], times)
    nt = repair(t, CFG["temperature"], times, -40)
    ok = (
        (nv <= 2)
        & (nt <= 2)
        & np.isfinite(t).all(1)
        & (np.abs(v.sum(1) - df.total_voltage.to_numpy()) < 0.5)
    )
    ok &= df.total_current.abs().to_numpy() <= CFG["max_current"]
    df = df.loc[ok].copy()
    v, t = v[ok], t[ok]
    df["cell_voltages"] = encode(v.round(6))
    df["probe_temps"] = encode(t.round(3))
    df["is_dirty"] = 0
    df["max_cell_v"], df["min_cell_v"] = v.max(1), v.min(1)
    df["max_cell_id"], df["min_cell_id"] = v.argmax(1) + 1, v.argmin(1) + 1
    df["delta_v"] = np.ptp(v, axis=1) * 1000
    df["max_temp"], df["min_temp"], df["delta_t"] = (
        t.max(1),
        t.min(1),
        np.ptp(t, axis=1),
    )
    df["clean_flag"] = (
        (nv[ok] > 0).astype(int)
        + 2 * (nt[ok] > 0)
        + 4 * (df.collect_time.diff().dt.total_seconds() > 30)
    )
    assert np.isfinite(v).all() and np.isfinite(t).all()
    return df


def process(vin):
    with connect() as c:
        df = clean(
            read(
                c, "SELECT * FROM ods_battery_telemetry_raw WHERE vin=%s", (vin,)
            ).drop(columns="id")
        )
        bulk(c, "dwd_battery_telemetry_clean", df)
        c.commit()
        return vin, len(df)


def run(c):
    c.commit()
    c.cursor().execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
    vins = read(
        c,
        "SELECT vin FROM dim_vehicle_battery WHERE vin NOT IN (SELECT DISTINCT vin FROM dwd_battery_telemetry_clean)",
    )
    c.commit()
    with ProcessPoolExecutor(max_workers=2) as pool:
        for result in pool.map(process, vins.vin):
            print(result, flush=True)
    stats = (
        read(
            c,
            "SELECT count(*) frames,count(distinct vin) vehicles,min(min_cell_v) lo,max(max_cell_v) hi,min(min_temp) cold,max(max_temp) hot,max(abs(total_current)) peak FROM dwd_battery_telemetry_clean",
        )
        .iloc[0]
        .to_dict()
    )
    assert (
        stats["vehicles"] == 50
        and 1.5 <= stats["lo"] <= stats["hi"] <= 4.5
        and -40 <= stats["cold"] <= stats["hot"] <= 120
        and stats["peak"] <= 600
    )
    return stats
