"""Read representative paired windows from the existing 7-day MySQL run."""

import json
import numpy as np
import pandas as pd
from ..db import read
from .simulation import KINDS, with_history
from .physics import drive_features, rest_features


def sample(c, vin, start, count, step):
    stamps = pd.date_range(start, periods=count, freq=f"{step}s")

    def fetch(times):
        sql = """SELECT collect_time,cell_voltages,probe_temps,soc,total_current
        FROM dwd_battery_telemetry_clean WHERE vin=%s AND collect_time IN ("""
        args = [vin] + [t.to_pydatetime() for t in times]
        return read(c, sql + ",".join(["%s"] * len(times)) + ")", args).set_index(
            "collect_time"
        )

    df = fetch(stamps)
    missing = stamps.difference(df.index)
    if len(missing):
        extras = pd.DatetimeIndex(
            [t + pd.Timedelta(seconds=s) for t in missing for s in [-10, 10]]
        )
        df = pd.concat([df, fetch(extras.difference(df.index))])
    a = np.array(
        [
            json.loads(r.cell_voltages)
            + json.loads(r.probe_temps)
            + [r.soc, r.total_current]
            for r in df.itertuples()
        ]
    )
    values = pd.DataFrame(a, index=df.index)
    for t in missing:
        # Only fill isolated gaps, never bridge an unobserved rest interval.
        values.loc[t] = (
            values.loc[t - pd.Timedelta(seconds=10)]
            + values.loc[t + pd.Timedelta(seconds=10)]
        ) / 2
    return values.loc[stamps].to_numpy()


def replay(c, observe=None):
    fleet = read(c, "SELECT * FROM dim_vehicle_battery ORDER BY vin")
    seg = read(
        c,
        """SELECT vin,scene_type,start_time,duration_sec FROM dws_scene_segments
        WHERE scene_type IN ('DRIVING','STATIC_REST') ORDER BY vin,start_time""",
    )
    drives, rests, days = [], [], []
    for row in fleet.itertuples():
        g = seg[seg.vin == row.vin]
        pair = g.pivot_table(
            index=g.start_time.dt.date,
            columns="scene_type",
            values="duration_sec",
            aggfunc="min",
        )
        if (
            len(pair) != 7
            or pair.isna().any().any()
            or (pair.DRIVING < 900).any()
            or (pair.STATIC_REST < 21610).any()
        ):
            raise ValueError(f"{row.vin}: expected seven complete daily pairs")
        for _, daily in g.groupby(g.start_time.dt.date):
            if daily.scene_type.tolist() != ["DRIVING", "STATIC_REST"]:
                raise ValueError(f"{row.vin}: ambiguous daily windows")
            d, r = daily.start_time
            drives.append(sample(c, row.vin, d, 90, 10))
            rests.append(sample(c, row.vin, r, 121, 180))
            days.append(d)
    a, b = np.stack(drives), np.stack(rests)
    current = a[:, :, 33]
    cap = np.repeat(fleet.rated_capacity_ah.to_numpy() * fleet.soh.to_numpy(), 7)
    initial = a[:, 0, 32] / 100 + current[:, 0] / 360 / cap
    v = a[:, :, :24]
    temp = a[:, :, 24:32]
    if observe is not None:
        observe(v, current, initial, cap)
    cusum, r0 = drive_features(v, current, temp[:, 0].mean(1), initial, cap)
    delta = np.median(np.median(v, axis=2)[:, :, None] - v, axis=1) * 1000
    slope, leak, fixed, valid = rest_features(
        b[:, :, :24],
        b[:, :, 24:32].mean(2),
        np.linspace(0, 6, 121),
        cap,
        np.zeros_like(r0, dtype=bool),
    )
    heat = temp.mean(1)
    hot = np.repeat(heat - heat.mean(1, keepdims=True), 3, axis=1)
    x = np.stack(
        [
            delta,
            r0 - np.median(r0, axis=1, keepdims=True),
            cusum,
            fixed,
            slope,
            np.nan_to_num(leak),
            hot,
        ],
        axis=-1,
    )
    meta = dict(
        vin=fleet.vin.to_numpy(),
        kind=np.array(
            [KINDS.index(k.replace("SENSOR_DRIFT", "DRIFT")) for k in fleet.fault_type]
        ),
        cell=fleet.fault_cell_id.to_numpy() - 1,
        onset=np.array(
            [
                sum(t < inj for t in days[k * 7 : k * 7 + 7]) if pd.notna(inj) else 7
                for k, inj in enumerate(fleet.fault_inject_time)
            ]
        ),
    )
    return meta, with_history(x.reshape(-1, 7, 24, 7)), valid.reshape(-1, 7, 24)
