"""Synthetic sensor signal, sliding windows and event-level scoring for anomaly detection."""
import numpy as np


def make_signal(n=3000, period=96, noise=0.15, n_anomalies=0, seed=0):
    """Daily-style cycle + slow trend + noise. Anomalies are spikes, dips and short level shifts.
    Returns (signal, sorted array of anomaly start indices)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    x = np.sin(2 * np.pi * t / period) + 0.4 * np.sin(2 * np.pi * t / (period / 3)) + 0.0004 * t + rng.normal(0, noise, n)
    starts = []
    if n_anomalies:
        slots = np.linspace(period, n - period, n_anomalies).astype(int) + rng.integers(-10, 10, n_anomalies)
        for s in slots:
            kind = rng.integers(0, 3)
            length = [1, 1, 6][kind]
            x[s:s + length] += [rng.choice([-1, 1]) * rng.uniform(2.5, 4), rng.choice([-1, 1]) * rng.uniform(2.5, 4), rng.choice([-1, 1]) * 1.8][kind]
            starts.append(int(s))
    return x, np.array(sorted(starts), dtype=int)


def sliding_windows(x, width, stride=1):
    idx = np.arange(0, len(x) - width + 1, stride)
    return np.stack([x[i:i + width] for i in idx]), idx


def point_scores(window_errors, starts, width, n):
    """Score of a point = the largest reconstruction error among windows that contain it."""
    s = np.zeros(n)
    for e, a in zip(window_errors, starts):
        s[a:a + width] = np.maximum(s[a:a + width], e)
    return s


def to_events(flagged, max_gap=2):
    """Group flagged point indices into [start, end] events."""
    events = []
    for i in sorted(int(i) for i in flagged):
        if events and i - events[-1][1] <= max_gap:
            events[-1][1] = i
        else:
            events.append([i, i])
    return events


def evaluate_events(flagged, truth, tol=4):
    """Event-level precision/recall. A flagged event is correct if it is within `tol` points of a true anomaly."""
    events = to_events(flagged)
    hit = lambda ev, t: ev[0] - tol <= t <= ev[1] + tol
    tp = sum(any(hit(e, t) for t in truth) for e in events)
    found = sum(any(hit(e, t) for e in events) for t in truth)
    p = tp / len(events) if events else (1.0 if not len(truth) else 0.0)
    r = found / len(truth) if len(truth) else 1.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f1, "events": len(events)}
