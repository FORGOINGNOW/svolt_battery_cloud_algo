from concurrent.futures import ProcessPoolExecutor

import numpy as np
import orjson
from sklearn.linear_model import HuberRegressor
from .db import read, connect, CFG
from .stage1_data_simulator import ocv
from .stage2_data_cleaner import unpack


def zscore(a):
    return (a - a.mean()) / max(a.std(), 1e-9)


def ffrls(i, v, forget=0.98):
    # mV/A = mOhm. Ignore small steps dominated by ADC noise.
    x, y = np.diff(i), -1000 * np.diff(v, axis=0)
    p, r = 1.0, np.zeros(v.shape[1])
    for k in np.flatnonzero(abs(x) > 8):
        gain = p * x[k] / (forget + p * x[k] ** 2)
        r += gain * (y[k] - x[k] * r)
        p = (1 - gain * x[k]) * p / forget
    return r


def extract(g, scene):
    v, t = g["v"], g["t"]
    hours = g["hours"] - g["hours"][0]
    i, s = g["i"], g["s"]
    r = ffrls(i, v)
    med = np.median(v, axis=1)
    centered = v - v.mean(0)
    ref = med - med.mean()
    corr = (centered.T @ ref) / np.maximum(
        np.linalg.norm(centered, axis=0) * np.linalg.norm(ref), 1e-12
    )
    _, counts = np.unique(np.round((v - med[:, None]) * 1000), return_counts=True)
    prob = counts / counts.sum()
    entropy = -prob @ np.log2(prob)
    temp_rate = (t[-1] - t[0]) / max(hours[-1] * 60, 1 / 6)
    lag = net = leak = slope_z = static = dv = 0.0
    slopes = np.zeros(24)
    cell = r.argmax()
    if scene == "STATIC_REST":
        keep = hours >= 0.5 - 1e-8
        # Reduce correlated noise and preserve the full steady-state time span.
        x = hours[keep][::6, None]
        steady = v[keep] * 1000
        y = steady[::6] - steady[0]
        slopes = np.array([HuberRegressor(alpha=0).fit(x, col).coef_[0] for col in y.T])
        cell = slopes.argmin()
        static = slopes[cell]
        slope_z = zscore(slopes)[cell]
        # A leaking cell can move off the pack SOC plateau. Invert its own
        # temperature-corrected OCV at the center of the steady interval.
        grid = np.linspace(0, 1, 1001)
        corrected = v[keep, cell] - (t[keep, cell // 3] - 25) * 0.00008
        soc = np.interp(np.median(corrected), ocv(grid, 25), grid)
        gradient = (ocv(soc + 0.001, 25) - ocv(soc - 0.001, 25)) / 0.002
        leak = CFG["capacity"] * max(-static, 0) / max(gradient, 0.01)
        net = np.ptp(steady[-1]) - np.ptp(steady[0])
    elif scene == "CHARGE_END":
        target = v[np.argmin(abs(s - 95))]
        cell = target.argmin()
        lag = np.ptp(target) * 1000
    if len(i) > 1:
        # Condition voltage trend on current (linear partial regression).
        design = np.column_stack([hours, i, np.ones(len(i))])
        dv = np.linalg.lstsq(design, v * 1000, rcond=None)[0][0].min()
    residual = np.max(abs(v - ocv(s[:, None] / 100, t.mean(1)[:, None]))) * 1000
    detail = orjson.dumps(
        dict(r0=r, slopes=slopes, corr=corr), option=orjson.OPT_SERIALIZE_NUMPY
    ).decode()
    values = [
        r.max(),
        zscore(r).max(),
        dv,
        corr.min(),
        entropy,
        temp_rate.max() - temp_rate.mean(),
        static,
        leak,
        net,
        residual,
        lag,
        slope_z,
    ]
    if not np.isfinite(values).all():
        raise ValueError("Non-finite segment features")
    return (*map(float, values), int(cell + 1), detail)


def vehicle_features(vin):
    c = connect()
    seg = read(
        c, "SELECT * FROM dws_scene_segments WHERE vin=%s ORDER BY start_time", (vin,)
    )
    df = read(
        c,
        "SELECT collect_time,cell_voltages,probe_temps,total_current,soc FROM dwd_battery_telemetry_clean WHERE vin=%s ORDER BY collect_time",
        (vin,),
    )
    c.close()
    raw = dict(
        v=unpack(df.cell_voltages),
        t=unpack(df.probe_temps),
        i=df.total_current.to_numpy(),
        s=df.soc.to_numpy(),
        hours=(df.collect_time - df.collect_time.iloc[0]).dt.total_seconds().to_numpy()
        / 3600,
    )
    rows = []
    for row in seg.itertuples():
        a = df.collect_time.searchsorted(row.start_time)
        b = df.collect_time.searchsorted(row.end_time, side="right")
        values = extract({k: v[a:b] for k, v in raw.items()}, row.scene_type)
        rows.append((vin, row.end_time.to_pydatetime(), row.scene_type, *values))
    return rows


def run(c):
    vins = read(
        c,
        "SELECT vin FROM dim_vehicle_battery WHERE vin NOT IN (SELECT DISTINCT vin FROM ads_battery_features)",
    ).vin
    c.commit()
    with ProcessPoolExecutor(max_workers=3) as pool:
        for rows in pool.map(vehicle_features, vins):
            c.cursor().executemany(
                "INSERT INTO ads_battery_features VALUES (NULL,"
                + ",".join(["%s"] * 17)
                + ")",
                rows,
            )
            c.commit()
            print(rows[0][0], len(rows), flush=True)
    n = int(read(c, "SELECT count(*) n FROM ads_battery_features").n.iloc[0])
    assert n == read(c, "SELECT count(*) n FROM dws_scene_segments").n.iloc[0]
    return {"features": n}
