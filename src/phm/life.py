"""Cycle life from measured discharge capacity and a separate synthetic fleet."""

import math
import numpy as np


def life(q, nominal=2.0, limit=0.80, window=30):
    """Online trailing-mean EOL. RUL is null for insufficient or nondeclining history."""
    q = np.asarray(q, dtype=float)
    if len(q) == 0 or not np.isfinite(q).all() or min(q) <= 0:
        raise ValueError("invalid capacity")
    soh = q / nominal
    sm = np.array([soh[max(0, k - 4) : k + 1].mean() for k in range(len(q))])
    end = None
    estimates = []
    for k, value in enumerate(sm):
        if end is None and k >= 4 and value <= limit:
            end = k + 1
        pred = None
        if end is not None:
            pred = 0
        elif k + 1 >= window:
            slope = np.polyfit(np.arange(window), sm[k + 1 - window : k + 1], 1)[0]
            if slope < -1e-6:
                pred = math.ceil((value - limit) / -slope)
        estimates.append(pred)
    return sm, estimates, end


def simulated(vins, days=1825):
    """Daily scenarios, deliberately separate from NASA and the seven-day simulation."""
    for number, vin in enumerate(vins):
        rng = np.random.default_rng(3100 + number)
        d = np.arange(days)
        efc = rng.uniform(0.20, 1.1) * rng.uniform(0.2, 1.8, days)
        fast = rng.binomial(1, rng.uniform(0.05, 0.85), days)
        temp = (
            rng.uniform(12, 27)
            + 14 * np.sin(2 * np.pi * d / 365)
            + rng.normal(0, 3, days)
        )
        high = rng.uniform(0, 10, days)
        hot = np.maximum(0, temp - 30) * 0.55
        fade = (
            0.000024
            + 0.000105 * efc * (1 + 0.35 * fast)
            + 0.000004 * hot
            + 0.000002 * high
        )
        q = 133 * (1 - np.cumsum(fade))
        # Causal 90-day capacity trend for each day; no future crossing information.
        cycle = np.cumsum(efc)
        for k in range(days):
            pred = None
            if k >= 90:
                pred = max(0, math.ceil((q[k] - 106.4) * 90 / (q[k - 90] - q[k])))
            yield (
                vin,
                k + 1,
                float(q[k]),
                float(q[k] / 133),
                float(cycle[k]),
                float(cycle[k] * 266),
                int(fast[k]),
                float(hot[k]),
                float(high[k]),
                float(temp[k]),
                pred,
            )


def reference_rul(history, training):
    """Remaining cycles to the first 80% crossing on each reference trajectory."""
    sm, _, _ = life(history)
    estimates = []
    for q in training:
        curve, _, end = life(q)
        if end is None:
            continue
        # Monotone envelope of historical capacity. Align SOH, not cycle number.
        env = np.minimum.accumulate(curve[4:end])
        matched = np.searchsorted(-env, -sm, side="left")
        estimates.append(np.maximum(0, end - 5 - matched))
    if not estimates:
        raise ValueError("No complete training trajectories")
    return np.median(estimates, axis=0)
