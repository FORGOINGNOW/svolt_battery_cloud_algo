"""Vectorised pack diagnostics. Voltages in V, time in seconds unless noted."""

import numpy as np

SOC = np.array([0, 0.15, 0.30, 0.80, 0.92, 1.0])
OCV = np.array([2.60, 3.21, 3.28, 3.33, 3.38, 3.53])
GRAD = np.diff(OCV) / np.diff(SOC)


def voltage(soc, temp):
    return np.interp(soc, SOC, OCV) + (temp - 25) * 8e-5


def gradient(soc):
    return GRAD[np.searchsorted(SOC[1:-1], soc)]


def drive_features(v, i, temp, initial_soc, capacity, dt=10):
    """Scalar SOC EKF per cell with deterministic two-RC polarization states.
    v: pack x step x cell. Current is positive on discharge.
    """
    n, steps, cells = v.shape
    if steps < 2 or i.shape != (n, steps) or not np.isfinite(v).all():
        raise ValueError("Invalid drive window")
    state = np.broadcast_to(initial_soc[:, None], (n, cells)).copy().astype(float)
    var = np.full_like(state, 0.002**2)
    acc = np.zeros_like(state)
    maximum = np.zeros_like(state)
    rc = np.zeros((n, 2))
    a = np.exp(-dt / np.array([45.0, 300.0]))
    r = 0.00044 * np.exp(0.012 * (25 - temp))
    for k in range(steps):
        amps = i[:, k, None]
        state = np.clip(state - amps * dt / (3600 * capacity[:, None]), 0, 1)
        var += 2e-9
        h = gradient(state)
        pred = voltage(state, temp[:, None]) - amps * r[:, None] - rc.sum(1)[:, None]
        innovation = v[:, k] - pred
        gain = var * h / (h * h * var + 0.0015**2)
        state += gain * innovation
        var *= 1 - gain * h
        rc = rc * a + amps * (1 - a) * np.array([0.00009, 0.00006])
        # Remove common-mode model error before one-sided CUSUM (mV).
        loss = 1000 * (np.median(innovation, axis=1, keepdims=True) - innovation)
        acc = np.maximum(0, acc + loss - 0.45)
        maximum = np.maximum(maximum, acc)
    di = np.diff(i, axis=1)
    weights = di * (abs(di) > 8) * 0.98 ** np.arange(steps - 2, -1, -1)
    r0 = (
        -1000
        * np.einsum("bt,btc->bc", weights, np.diff(v, axis=1))
        / np.maximum((weights * di).sum(1)[:, None], 1e-9)
    )
    return maximum, r0


def rest_features(v, temp, hours, capacity, balanced):
    """Fit a two-exponential relaxation and drift by Huber IRLS.
    Fit all cells jointly in batches. A flagged balancing cell is ineligible.
    """
    if (
        len(hours) < 12
        or np.any(np.diff(hours) <= 0)
        or hours[-1] < 2
        or not np.isfinite(v).all()
    ):
        raise ValueError("Need a finite ordered rest sequence spanning at least 2 h")
    y = (v - (temp[:, :, None] - 25) * 8e-5) * 1000
    h = hours - hours[0]
    x = np.stack([np.ones_like(h), np.exp(-h / 0.10), np.exp(-h / 0.65), h], axis=1)
    shape = y.shape[::2]
    obs = y.transpose(0, 2, 1).reshape(-1, len(h))
    b = obs @ np.linalg.pinv(x).T
    for _ in range(3):
        err = obs - b @ x.T
        scale = np.maximum(0.15, 1.4826 * np.median(abs(err), axis=1))
        w = np.minimum(1, 1.345 * scale[:, None] / np.maximum(abs(err), 1e-8))
        normal = (x.T[None, :, :] * w[:, None, :]) @ x
        b = np.linalg.solve(normal, ((w * obs) @ x)[:, :, None])[:, :, 0]
    slope = -b[:, 3].reshape(shape)
    sd = (scale * np.sqrt(np.linalg.inv(normal)[:, 3, 3])).reshape(shape)
    soc = np.interp((b[:, 0] + b[:, 3] * np.median(h)) / 1000, OCV, SOC).reshape(shape)
    grad = gradient(soc)
    valid = (grad > 0.15) & (~balanced) & (soc > 0) & (soc < 1)
    lower = np.maximum(0, slope - 1.96 * sd)
    leak = np.where(valid, lower * capacity[:, None] / grad, np.nan)
    # Independent legacy comparator: straight line after a fixed 30 minute delay.
    keep = h >= 0.5
    centered = h[keep] - h[keep].mean()
    fixed = -np.einsum("btc,t->bc", v[:, keep] * 1000, centered) / (centered @ centered)
    return slope, leak, fixed, valid
