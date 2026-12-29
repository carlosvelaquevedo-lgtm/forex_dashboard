"""Range and touch odds. No direction: up and down are equally likely.

Port of the Forex odds page: GARCH(1,1) volatility, past moves resampled with a random sign,
Brownian bridge for touches inside a day.
"""
from dataclasses import dataclass

import numpy as np

# Long moves are smaller than daily volatility implies (variance ratio, 1999-2018, from Forex odds v1).
VR = {1: 1.0, 5: 0.97, 21: 0.89, 63: 0.84, 126: 0.82, 252: 0.74}
MIN_DAYS = 400


@dataclass
class Vol:
    longrun: float
    a: float
    b: float
    now: float  # variance for the next day
    z: np.ndarray  # past moves divided by their volatility


def fit(close: np.ndarray) -> Vol:
    r = np.diff(np.log(np.asarray(close, float)))
    r = r[np.isfinite(r)]
    if len(r) < MIN_DAYS:
        raise ValueError(f"needs {MIN_DAYS} days of prices")
    sq = r**2
    kernel = np.ones(252) / 252
    longrun = float(np.median(np.convolve(sq, kernel, "valid")))
    a, p = (g.ravel() for g in np.meshgrid(np.arange(0.01, 0.13, 0.01), [0.93, 0.95, 0.965, 0.975, 0.985, 0.992]))
    b, h, ll = p - a, np.full(a.size, longrun), np.zeros(a.size)
    path = np.empty((len(sq), a.size))
    for t, x in enumerate(sq):
        path[t] = h
        ll -= np.log(h) + x / h
        h = (1 - p) * longrun + a * x + b * h
    k = int(np.argmax(ll))
    z = np.abs(r) / np.sqrt(path[:, k])
    return Vol(longrun, float(a[k]), float(b[k]), float(h[k]), z / np.sqrt((z**2).mean()))


def _step_scale(days: int) -> np.ndarray:
    hs = np.array([0, *VR])
    total = np.interp(np.arange(days + 1), hs, hs * np.array([0, *VR.values()]))
    return np.diff(total)


def simulate(v: Vol, days: int, n: int = 6000, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Log-price paths and the variance used for each step. Mirrored, so exactly symmetric."""
    rng, half, m = np.random.default_rng(seed), n // 2, _step_scale(days)
    z = rng.choice(v.z, (half, days)) * rng.choice([-1, 1], (half, days))
    h, x, var = np.full(half, v.now), np.empty((half, days)), np.empty((half, days))
    for t in range(days):
        r = np.sqrt(h) * z[:, t]
        x[:, t], var[:, t] = r * np.sqrt(m[t]), h * m[t]
        h = (1 - v.a - v.b) * v.longrun + v.a * r**2 + v.b * h
    x = x.cumsum(axis=1)
    return np.vstack([x, -x]), np.vstack([var, var])


def ranges(x: np.ndarray, share: float) -> np.ndarray:
    """Half-width, in log terms, that holds `share` of paths on each day."""
    return np.quantile(np.abs(x), share, axis=0)


def _hit(level: float, x: np.ndarray, var: np.ndarray) -> np.ndarray:
    prev = np.hstack([np.zeros((len(x), 1)), x[:, :-1]])
    side = np.sign(level)
    d0, d1 = side * (level - prev), side * (level - x)
    return np.where((d0 <= 0) | (d1 <= 0), 1.0, np.exp(-2 * np.maximum(d0, 0) * np.maximum(d1, 0) / var))


def first_touch(x, var, target: float, stop: float) -> dict:
    """Odds that target or stop (log distances, opposite signs) is reached first."""
    if target * stop >= 0:
        raise ValueError("target and stop must be on opposite sides of the price")
    a, b = _hit(target, x, var), _hit(stop, x, var)
    alive = np.cumprod((1 - a) * (1 - b), axis=1)
    before = np.hstack([np.ones((len(x), 1)), alive[:, :-1]])
    t, s = float((before * a * (1 - b / 2)).sum(1).mean()), float((before * b * (1 - a / 2)).sum(1).mean())
    return {"target": t, "stop": s, "neither": max(0.0, 1 - t - s)}
