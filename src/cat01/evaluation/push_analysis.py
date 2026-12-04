"""Analysis of push-recovery trials (pure NumPy; plotting lives in the script).

The design is *paired*: every (state, direction, impulse, duration, seed) is
run once per condition with identical friction, timing and direction jitter.
Differences between conditions are therefore estimated with a paired
bootstrap — resampling matched disturbance units, not individual trials —
which removes disturbance-to-disturbance variance from the comparison.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from cat01.evaluation.metrics import bootstrap_ci, critical_impulse, wilson_interval

UNIT = ("state", "direction", "impulse", "duration", "seed")


def _bool(v) -> bool:
    return v if isinstance(v, bool) else str(v) == "True"


def success_table(rows: list[dict]) -> dict:
    """{(condition, state, direction, impulse): (k, n, lo, hi)} pooled over durations/seeds."""
    acc = defaultdict(lambda: [0, 0])
    for r in rows:
        key = (r["condition"], r["state"], r["direction"], float(r["impulse"]))
        acc[key][0] += _bool(r["success"])
        acc[key][1] += 1
    return {k: (s, n, *wilson_interval(s, n)) for k, (s, n) in acc.items()}


def critical_impulses(rows: list[dict], n_boot: int = 500) -> dict:
    """{(condition, state, direction): (J50, ci_lo, ci_hi)} via logistic fit + bootstrap."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["condition"], r["state"], r["direction"])].append(
            (float(r["impulse"]), float(_bool(r["success"])))
        )
    out = {}
    for key, pts in groups.items():
        data = np.array(pts)
        j50 = critical_impulse(data[:, 0], data[:, 1])
        lo, hi = bootstrap_ci(data, lambda d: critical_impulse(d[:, 0], d[:, 1]), n_boot)
        out[key] = (j50, lo, hi)
    return out


def paired_success_difference(
    rows: list[dict], cond_a: str, cond_b: str, n_boot: int = 2000, **filters
) -> tuple[float, float, float, int]:
    """Success rate of A minus B on matched units: (diff, ci_lo, ci_hi, n_units)."""
    by_unit = defaultdict(dict)
    for r in rows:
        if any(str(r[k]) != str(v) for k, v in filters.items()):
            continue
        by_unit[tuple(str(r[k]) for k in UNIT)][r["condition"]] = _bool(r["success"])
    pairs = np.array(
        [(u[cond_a], u[cond_b]) for u in by_unit.values() if cond_a in u and cond_b in u],
        dtype=float,
    )
    if len(pairs) == 0:
        return (float("nan"), float("nan"), float("nan"), 0)
    diff = float(np.mean(pairs[:, 0] - pairs[:, 1]))
    lo, hi = bootstrap_ci(pairs, lambda d: float(np.mean(d[:, 0] - d[:, 1])), n_boot)
    return diff, lo, hi, len(pairs)


def mean_ci(values: list[float], n_boot: int = 1000) -> tuple[float, float, float]:
    v = np.array([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return (float("nan"), float("nan"), float("nan"))
    lo, hi = bootstrap_ci(v, np.mean, n_boot)
    return float(np.mean(v)), lo, hi
