import numpy as np
from .db import read, CFG

MINIMUM = {
    "DRIVING": 600,
    "FAST_CHARGE": 300,
    "STATIC_REST": 7200,
    "CHARGE_END": 10,
    "SLOW_CHARGE": 10,
}


def split(df):
    i = df.total_current
    charging = df.charge_status.isin([1, 2]) & (i <= -0.5)
    df["scene"] = np.select(
        [
            charging & (df.soc >= 92),
            charging & (i < -0.8 * CFG["capacity"]),
            charging,
            i > 2,
            i.abs() < 0.5,
        ],
        ["CHARGE_END", "FAST_CHARGE", "SLOW_CHARGE", "DRIVING", "STATIC_REST"],
        "OTHER",
    )
    changed = df.scene.ne(df.scene.shift()) | (
        df.collect_time.diff().dt.total_seconds() > 30
    )
    for _, g in df.groupby(changed.cumsum()):
        scene = g.scene.iloc[0]
        t0, t1 = g.collect_time.iloc[[0, -1]]
        duration = int((t1 - t0).total_seconds()) + 10
        if duration >= MINIMUM.get(scene, np.inf):
            yield (
                g.vin.iloc[0],
                scene,
                t0.to_pydatetime(),
                t1.to_pydatetime(),
                duration,
                float(g.soc.iloc[0]),
                float(g.soc.iloc[-1]),
                float(g.total_current.mean()),
                float((g.max_temp + g.min_temp).mean() / 2),
            )


def run(c):
    cur = c.cursor()
    cur.execute("DELETE FROM dws_scene_segments")
    for vin in read(c, "SELECT vin FROM dim_vehicle_battery").vin:
        df = read(
            c,
            "SELECT vin,collect_time,total_current,charge_status,soc,max_temp,min_temp FROM dwd_battery_telemetry_clean WHERE vin=%s ORDER BY collect_time",
            (vin,),
        )
        cur.executemany(
            "INSERT INTO dws_scene_segments VALUES(NULL,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            list(split(df)),
        )
    counts = (
        read(
            c,
            "SELECT scene_type,count(*) n FROM dws_scene_segments GROUP BY scene_type",
        )
        .set_index("scene_type")
        .n.to_dict()
    )
    assert set(counts) == set(MINIMUM)
    return counts
