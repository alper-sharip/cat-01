"""Statistics for experiments (pure NumPy, no SciPy).

* ``wilson_interval`` — confidence interval for a success rate. Better than
  "p ± 1.96·sqrt(p(1-p)/n)", which breaks down near 0 % and 100 %.
* ``fit_logistic`` — P(success | impulse) = 1 / (1 + exp(-(a + b·J))),
  fitted by Newton's method (iteratively reweighted least squares). The
  **critical impulse** J50 = -a / b is where success drops to 50 %.
* ``bootstrap_ci`` — resample trials with replacement, recompute the
  statistic, and take percentiles: a confidence interval with no
  distributional assumptions.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def fit_logistic(x: np.ndarray, y: np.ndarray, ridge: float = 1e-3, iters: int = 50):
    """Return (a, b) for P(y=1|x) = sigmoid(a + b x). A tiny ridge keeps the fit
    finite when the data are perfectly separated."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    X = np.column_stack([np.ones_like(x), x])
    w = np.zeros(2)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(X @ w)))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None]) + ridge * np.eye(2)
        g = X.T @ (y - p) - ridge * w
        step = np.linalg.solve(H, g)
        w += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(w[0]), float(w[1])


def critical_impulse(x: np.ndarray, y: np.ndarray) -> float:
    """Impulse at which the fitted success probability is 50 % (nan if undefined).

    Returns +inf if no failures were observed (threshold beyond the tested range)
    and nan if the fit does not decrease with impulse.
    """
    y = np.asarray(y)
    if y.all():
        return float("inf")
    if not y.any():
        return 0.0
    a, b = fit_logistic(x, y)
    if b >= 0:
        return float("nan")
    return -a / b


def bootstrap_ci(
    data: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    n_resamples: int = 1000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI of ``statistic`` over rows of ``data``."""
    rng = np.random.default_rng(seed)
    data = np.asarray(data)
    stats = []
    for _ in range(n_resamples):
        idx = rng.integers(0, len(data), len(data))
        v = statistic(data[idx])
        if np.isfinite(v):
            stats.append(v)
    if not stats:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(stats, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)
