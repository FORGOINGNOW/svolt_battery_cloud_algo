"""Seeded daily windows. No injected R0 ramp or label-derived feature."""

import numpy as np
from .physics import drive_features, rest_features, voltage

SIZES = {"train": 500, "validation": 150, "test": 200, "challenge": 150}
DAYS = 5
CELLS = 24
FEATURES = [
    "压差偏离",
    "内阻偏离",
    "EKF 累积残差",
    "固定窗口压降",
    "双指数压降",
    "漏电下界",
    "局部温升",
    "跨日压差增长",
]
KINDS = [
    "NORMAL",
    "BALANCE",
    "DRIFT",
    "AGING",
    "COLD",
    "ISC_MILD",
    "ISC_SEVERE",
    "SELF_DISCHARGE",
]


def cohort(split, seed):
    n = SIZES[split]
    rng = np.random.default_rng(
        np.random.SeedSequence([seed, list(SIZES).index(split)])
    )
    # 20% positives, with disjoint IDs and independent streams for all four sets.
    labels = np.array(
        ([0] * 20 + [1] * 5 + [2] * 5 + [3] * 5 + [4] * 5 + [5] * 4 + [6] * 2 + [7] * 4)
        * (n // 50)
    )
    rng.shuffle(labels)
    return (
        dict(
            vin=np.array([f"{split.upper()}-{seed}-{k+1:04}" for k in range(n)]),
            kind=labels,
            cell=rng.integers(CELLS, size=n),
            onset=rng.integers(1, 3, size=n),
        ),
        rng,
    )


def simulate(split, seed, observe=None):
    meta, rng = cohort(split, seed)
    kind, j, on = (meta[k] for k in ("kind", "cell", "onset"))
    n = len(kind)
    idx = np.arange(n)
    # Expose fitting and threshold selection to both measurement regimes.
    hard = np.full(n, split == "challenge")
    if split in ("train", "validation"):
        hard = rng.random(n) < 0.35
    cells = np.arange(CELLS)[None, :] == j[:, None]
    cap = 133 * rng.uniform(0.82, 1, n)
    ambient = rng.uniform(5, 36, n)
    ambient[kind == 4] = rng.uniform(np.where(hard[kind == 4], -20, -10), 0)
    rbase = rng.normal(0.44, 0.023, (n, CELLS)) + cells * (kind == 3)[:, None] * 0.16
    bias = rng.normal(0, 0.0008, (n, CELLS))
    # Correlated capacity dispersion grows with accumulated equivalent throughput.
    spread = rng.normal(0, 0.00035, (n, CELLS))
    leaked = np.zeros((n, CELLS))
    result, eligible = [], []
    noise = np.where(hard, 0.00085, 0.00035)[:, None, None]
    for day in range(DAYS):
        progress = np.clip((day - on + 1) / 3, 0, 1)
        amp = (
            np.select([kind == 5, kind == 6, kind == 7], [0.04, 0.28, 0.16], 0.0)
            * progress
        )
        amp *= np.where(hard, 0.60, 1.0)
        current_leak = amp[:, None] * cells
        temp = ambient + 4 * np.sin(day * 1.4) + rng.normal(0, 1, n)
        start = rng.uniform(0.93, 0.97, n)
        i = rng.uniform(5, 85, (n, 90))
        i[:, ::7] *= -0.35
        charge = start[:, None] - i.cumsum(1) / 360 / cap[:, None]
        s = charge[:, :, None] + (bias + day * spread - leaked)[:, None, :]
        rc = np.zeros((n, 2))
        a = np.exp(-10 / np.array([48.0, 320.0]))
        pol = np.zeros_like(i)
        for k in range(i.shape[1]):
            pol[:, k] = rc.sum(1)
            rc = a * rc + i[:, k, None] * (1 - a) * np.array([0.000093, 0.000057])
        r = rbase * np.exp(0.012 * (25 - temp[:, None]))
        v = (
            voltage(s, temp[:, None, None])
            - i[:, :, None] * r[:, None, :] / 1000
            - pol[:, :, None]
        )
        drift = (kind == 2) | (hard & (idx % 7 == 0))
        v[idx, :, j] += drift[:, None] * 0.012 * np.sin(np.arange(90) / 3)
        v += rng.normal(0, noise, v.shape)
        v = np.where(hard[:, None, None], np.round(v, 3), np.round(v, 4))
        if observe is not None:
            observe(v, i, start, cap)
        cusum, r0 = drive_features(v, i, temp, start, cap)
        delta = np.median(np.median(v, axis=2)[:, :, None] - v, axis=1) * 1000
        # A representative post-charge rest, six hours sampled every 3 minutes.
        h = np.linspace(0, 6, 121)
        h3 = h[None, :, None]
        t = temp[:, None] + rng.uniform(-6, 6, n)[:, None] * np.sin(h / 4)
        soc = rng.uniform(0.94, 0.98, n)
        soc[hard & (idx % 3 == 0)] = 0.68
        bal = cells & ((kind == 1) | (hard & (idx % 11 == 0)))[:, None]
        lost = current_leak[:, None, :] * h3 / cap[:, None, None]
        rest_soc = (soc[:, None] + bias + day * spread - leaked)[:, None, :] - lost
        rest_soc = rest_soc - bal[:, None, :] * np.minimum(h3, 2) * 0.0015
        u = voltage(rest_soc, t[:, :, None])
        for tau, amplitude in [(0.1, 0.009), (0.65, 0.003)]:
            actual = tau * rng.uniform(
                np.where(hard, 0.7, 0.9)[:, None, None],
                np.where(hard, 1.35, 1.1)[:, None, None],
                (n, 1, CELLS),
            )
            u += rng.uniform(0.5, 1.5, (n, 1, CELLS)) * amplitude * np.exp(-h3 / actual)
        u[idx, :, j] += drift[:, None] * rng.uniform(-0.00035, 0.00035, n)[:, None] * h
        u += rng.normal(0, noise, u.shape)
        u = np.where(hard[:, None, None], np.round(u, 3), np.round(u, 4))
        slope, leak, fixed, valid = rest_features(u, t, h, cap, bal)
        # Heat is measured per probe (three cells), not as a cell-level truth channel.
        heat = rng.normal(0, 0.12, (n, 8))
        heat[idx, j // 3] += (kind != 7) * amp * 3.3 * 1.7
        hot = np.repeat(heat - heat.mean(1, keepdims=True), 3, axis=1)
        features = np.stack(
            [
                delta,
                r0 - np.median(r0, axis=1, keepdims=True),
                cusum,
                fixed,
                np.where(bal, 0, slope),
                np.nan_to_num(leak),
                hot,
            ],
            axis=-1,
        )
        result.append(features)
        eligible.append(valid)
        leaked += current_leak * (np.where(kind == 7, 6, 24) / cap)[:, None]
    return meta, with_history(np.stack(result, axis=1)), np.stack(eligible, axis=1)


def with_history(x):
    # Difference from the first observed drive. Never use a future day.
    return np.concatenate([x, x[..., :1] - x[:, :1, :, :1]], axis=-1)
