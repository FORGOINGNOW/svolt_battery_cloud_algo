import numpy as np
import pandas as pd
import orjson
from scipy.signal import lfilter
from .db import CFG, bulk, read, connect
from concurrent.futures import ProcessPoolExecutor

START = pd.Timestamp("2026-01-01")
TYPES = (
    ["NORMAL"] * 35
    + ["ISC_MILD"] * 5
    + ["ISC_SEVERE"] * 3
    + ["SELF_DISCHARGE"] * 5
    + ["SENSOR_DRIFT"] * 2
)


def ocv(s, t):
    return (
        np.interp(s, [0, 0.15, 0.3, 0.8, 0.92, 1], [2.6, 3.21, 3.28, 3.33, 3.38, 3.53])
        + (t - 25) * 0.00008
    )


def rc(i, tau, resistance):
    a = np.exp(-10 / tau)
    return lfilter([0, (1 - a) * resistance], [1, -a], i)


def encode(a):
    return [
        orjson.dumps(row, option=orjson.OPT_SERIALIZE_NUMPY).decode()
        for row in np.ascontiguousarray(a)
    ]


def simulate(n, kind, days=7):
    rng = np.random.default_rng(CFG["seed"] + n)
    vin = f"SVOLT_L600_{n:03}"
    j = int(rng.integers(24))
    soh, ambient = rng.uniform(0.85, 1), rng.uniform(-10, 40)
    cap = CFG["capacity"] * soh
    # Each daily cycle returns to 96% SOC. Positive current discharges.
    current = np.zeros((days, 8640))
    drive = rng.uniform(12, 70, (days, 720))
    current[:, 360:1080] = drive
    for day in range(days):
        length = 180 if day % 2 == 0 else 540
        current[day, 1440 : 1440 + length] = -drive[day].sum() / length
    i = current.ravel()
    size = len(i)
    step = np.arange(size)
    progress = np.clip((step - 8640) / (size - 8640), 0, 1)
    base = 0.96 - i.cumsum() / 360 / cap
    temp = ambient + rc(i * i, 900, 0.00022)
    probes = temp[:, None] + rng.normal(0, 0.04, (size, 8))
    r = rng.uniform(0.404, 0.47, 24)[None, :] + np.zeros((size, 1))
    s = base[:, None] + rng.normal(0, 0.0004, 24)
    pol = rc(i, 45, 0.00009) + rc(i, 300, 0.00006)
    if kind.startswith("ISC"):
        resistance = (500 if kind == "ISC_MILD" else 50) * 10 ** (-progress)
        r[:, j] += progress * (0.52 if kind == "ISC_MILD" else 0.98)
        u = ocv(base, temp) - i * r[:, j] / 1000 - pol
        leak = (progress > 0) * u / resistance
        s[:, j] -= leak.cumsum() / cap / 360
        probes[:, j // 3] += rc(leak**2 * resistance, 900, 3.5)
    if kind == "SELF_DISCHARGE":
        leak = (i == 0) * (progress > 0) * (0.05 + 0.25 * progress)
        s[:, j] -= leak.cumsum() / cap / 360
    v = (
        ocv(s, temp[:, None])
        - i[:, None] * r / 1000
        - pol[:, None]
        + rng.normal(0, 0.00022, s.shape)
    )
    total = v.sum(1)
    if kind == "SENSOR_DRIFT":
        v[:, j] += (progress > 0) * (i != 0) * 0.054 * np.sin(step / 3)
    dirty = rng.random(size) < 0.028
    idx = np.flatnonzero(dirty)
    v[idx[::2], 0] = rng.choice([0, 65.535], len(idx[::2]))
    probes[idx[1::2], 0] = rng.choice([-40, 215], len(idx[1::2]))
    df = pd.DataFrame(
        dict(
            vin=vin,
            collect_time=START + pd.to_timedelta(step * 10, unit="s"),
            vehicle_status=np.where(i > 0, 1, 2),
            charge_status=np.where(i < 0, 1, 3),
            total_voltage=total,
            total_current=i,
            soc=base * 100,
            insulation_res=1500,
            cell_voltages=encode(v.round(5)),
            probe_temps=encode(probes.round(2)),
            is_dirty=dirty.astype(int),
        )
    )
    df = df.drop([d * 8640 + k for d in range(days) for k in range(1300, 1308)])
    dup = df.sample(frac=0.002, random_state=n).assign(is_dirty=1)
    df = pd.concat([df, dup]).sample(frac=1, random_state=n)
    label = (
        vin,
        "L600_133Ah_LFP",
        CFG["capacity"],
        24,
        kind,
        j + 1 if kind != "NORMAL" else 0,
        (START + pd.Timedelta(days=1)).to_pydatetime() if kind != "NORMAL" else None,
        (
            (START + pd.Timedelta(days=1 + 0.9 * (days - 1))).to_pydatetime()
            if kind.startswith("ISC") or kind == "SELF_DISCHARGE"
            else None
        ),
        float(soh),
        float(ambient),
    )
    return label, df


def ingest(task):
    n, kind = task
    label, df = simulate(n, kind)
    with connect() as c:
        c.cursor().execute(
            "INSERT INTO dim_vehicle_battery VALUES (" + ",".join(["%s"] * 10) + ")",
            label,
        )
        bulk(c, "ods_battery_telemetry_raw", df)
        c.commit()
    return n, kind, len(df)


def run(c):
    done = set(read(c, "select vin from dim_vehicle_battery").vin)
    c.commit()
    tasks = [
        (n, kind) for n, kind in enumerate(TYPES, 1) if f"SVOLT_L600_{n:03}" not in done
    ]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for result in pool.map(ingest, tasks):
            print(result, flush=True)
    stats = (
        read(
            c,
            "SELECT count(*) frames,avg(is_dirty)+0e0 dirty FROM ods_battery_telemetry_raw",
        )
        .iloc[0]
        .to_dict()
    )
    assert stats["frames"] > 3000000 and 0.025 < stats["dirty"] < 0.035
    assert len(read(c, "SELECT vin FROM dim_vehicle_battery")) == 50
    return stats
