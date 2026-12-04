"""Scripted whole-body behaviours built from joint-space trajectories."""

from __future__ import annotations

import numpy as np


def min_jerk(s: float) -> float:
    """Minimum-jerk blend 0 -> 1 for s in [0, 1]: 10s^3 - 15s^4 + 6s^5.

    Starts and ends with zero velocity and zero acceleration, so the motors
    are not slammed — the standard choice for smooth point-to-point motion.
    """
    s = min(max(s, 0.0), 1.0)
    return s**3 * (10 - 15 * s + 6 * s * s)


class JointTrajectory:
    """Blend joint targets through waypoints, each reached in ``durations[i]`` s."""

    def __init__(self, start: np.ndarray, waypoints: list[np.ndarray], durations: list[float]):
        self.points = [np.asarray(start, float)] + [np.asarray(w, float) for w in waypoints]
        self.durations = list(durations)
        self.t = 0.0

    @property
    def done(self) -> bool:
        return self.t >= sum(self.durations)

    def step(self, dt: float) -> np.ndarray:
        self.t += dt
        t = self.t
        for i, d in enumerate(self.durations):
            if t <= d:
                a = min_jerk(t / d)
                return (1 - a) * self.points[i] + a * self.points[i + 1]
            t -= d
        return self.points[-1].copy()
