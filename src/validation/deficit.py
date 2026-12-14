"""Causal cell-to-pack charge deficit from voltage and operating signals only."""

import numpy as np
from .physics import gradient, voltage


def remove_periodic(y, current):
    # Search only high-amplitude narrowband contamination. Discard low
    # frequencies (< 3 complete periods) to preserve the underlying trend.
    steps = y.shape[1]
    t = np.arange(steps, dtype=float)
    t0 = (t - t.mean()) / steps
    base = np.stack(
        [np.ones_like(current), current, np.broadcast_to(t0, current.shape)], axis=-1
    )
    residual = y - base @ (np.linalg.pinv(base) @ y)
    ix, jx = np.where(residual.std(1) > 3.0)
    if not len(ix):
        return y
    seq = residual[ix, :, jx]
    nfft = 4096
    power = abs(np.fft.rfft(seq, n=nfft)) ** 2
    power[:, : int(np.ceil(3 * nfft / steps))] = 0.0
    freq = power.argmax(1) / nfft
    angle = 2 * np.pi * freq[:, None] * t
    wave = np.stack([np.cos(angle), np.sin(angle)], axis=2)
    design = np.concatenate([base[ix], wave], axis=-1)
    coef = np.linalg.pinv(design) @ y[ix, :, jx, None]
    harmonic = (wave @ coef[:, -2:, :])[:, :, 0]
    good = (seq - harmonic).std(1) < 0.45 * seq.std(1)
    y[ix[good], :, jx[good]] -= harmonic[good]
    return y


def estimate(v, i, initial, cap):
    """Fit Vmedian - Vcell = OCV(s) - OCV(s-d) + I * delta_R, in mV."""
    s = initial[:, None] - np.cumsum(i, axis=1) / (360 * cap[:, None])
    y = 1000 * (np.median(v, axis=2, keepdims=True) - v)
    y = remove_periodic(y, i)
    current = i[:, :, None]
    ref = voltage(s, 25)[:, :, None]
    d = np.zeros_like(y[:, 0])
    # Eliminate the slope on current before fitting the SOC shift.
    denom = np.maximum((current**2).sum(1), 1.0)
    for _ in range(4):
        local = s[:, :, None] - d[:, None, :] / 1000
        basis = gradient(local)
        residual = y - 1000 * (ref - voltage(local, 25))
        projected = basis - current * ((basis * current).sum(1) / denom)[:, None, :]
        d += np.clip(
            (projected * residual).sum(1) / np.maximum((projected**2).sum(1), 1),
            -20,
            20,
        )
    residual -= current * ((residual * current).sum(1) / denom)[:, None, :]
    noise = np.sqrt((residual**2).mean(1))
    return d, noise


def enrich(source):
    """Only the drive-window signals reach the estimator. Labels stay outside."""
    traces = []

    def observe(v, i, start, cap):
        traces.append(np.stack(estimate(v, i, start, cap), axis=-1))

    meta, x, valid = source(observe)
    if len(traces) == 1:
        extra = traces[0].reshape(*x.shape[:3], 2)
    else:
        extra = np.stack(traces, axis=1)
    return meta, np.concatenate([x, extra], axis=-1), valid


def indicators(x):
    """Score each prefix with up to five recent windows. Units are permille SOC."""
    if x.ndim != 4 or x.shape[-1] != 10 or not np.isfinite(x).all():
        raise ValueError("Expected finite vehicle x day x cell x 10 data")
    d = x[..., 8]
    accel = np.zeros_like(d)
    persistent = np.zeros_like(d)
    for k in range(2, x.shape[1]):
        start = max(0, k - 4)
        hist = d[:, start : k + 1]
        length = hist.shape[1]
        t = np.arange(length) - (length - 1) / 2
        u = t * t - np.mean(t * t)
        # Second derivative of a quadratic with a free intercept and linear term.
        curvature = hist.transpose(0, 2, 1) @ (2 * u / (u @ u))
        # Shorter fits have higher sampling variance. Five-day fit gets full weight.
        reliability = np.sqrt((u @ u) / 14)
        rms = np.max(x[:, start : k + 1, :, 9], axis=1)
        confidence = np.minimum(1, 2 / np.maximum(rms, 1e-6))
        accel[:, k] = np.maximum(0, curvature) * reliability * confidence
        # Independent path for steady losses: persistent compensated rest slope
        # and a growing deficit must be present on the same cell.
        slope = np.minimum(x[:, k, :, 4], x[:, k - 1, :, 4])
        rate = (hist[:, -1] - hist[:, 0]) / (length - 1)
        persistent[:, k] = np.maximum(0, np.minimum(rate / 2, slope / 0.5)) * confidence
    return accel, persistent


def risk(x):
    a, p = indicators(x)
    evidence = np.maximum(a, p)
    return evidence / (1 + evidence)


def calibrate(meta, scores):
    """Separate positive/negative vehicle peaks; maximize the clean margin if possible."""
    from .evaluation import evaluate

    if not (meta["kind"] < 5).any() or not (meta["kind"] >= 5).any():
        raise ValueError("Need fault and control VINs")
    peaks = np.unique(scores.max(2))
    feasible = []
    for cutoff in (peaks[:-1] + peaks[1:]) / 2:
        stats = evaluate(meta, scores, cutoff)
        if stats["fpr"] > 0.01:
            continue
        # Allow stricter operating points than the requested 2% ceiling.
        margin = np.abs(peaks - cutoff).min()
        feasible.append(
            (stats["f2"] - stats["fpr"], stats["localization"], margin, float(cutoff))
        )
    if not feasible:
        raise ValueError("No admissible operating point")
    return max(feasible)[-1]
