"""Spine controllers for the three experimental conditions.

* rigid  — no spine joints exist (model variant); targets are ignored.
* locked — the joints exist and a PD loop holds them at 0 rad.
* active — a *scripted* reactive controller, defined below.

The active law is a first, hand-designed heuristic — not an optimal
controller. Its two terms, each with a physical motivation:

1. **Turn assist (yaw):** bend the spine into a commanded turn, the way a
   cat's body curves when it turns. ``yaw = k_turn * yaw_rate_cmd``.
   **Off by default (k_turn = 0) since 2026-12-18:** with this gait, any bend
   made turning slower and less steady (experiments/turning_fix), and making
   the foot placement spine-aware did not rescue it.
2. **Disturbance response:** react to the measured base velocity error and
   pitch rate:
   ``yaw   += k_lat * v_y_error``  (bend the front half relative to the rear
   in response to lateral motion), and
   ``pitch  = -k_pitch_rate * pitch_rate`` (counter-rotate the front segment
   against body pitching, using the front half as a reaction mass).

Gain *signs and magnitudes* are tuned on a separate tuning seed set before the
evaluation runs (see docs/experiments.md), never on the evaluation data.
A first-order low-pass keeps the targets smooth.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cat01.config import RobotSpec
from cat01.locomotion.gait import Command
from cat01.sensors.state import RobotState


@dataclass
class ActiveSpineGains:
    k_turn: float = 0.0  # rad per (rad/s) of commanded yaw rate (0.3 until 2026-12-18)
    k_lat: float = 0.0  # rad per (m/s) of lateral velocity error
    k_pitch_rate: float = 0.0  # rad per (rad/s) of base pitch rate
    tau_filter: float = 0.05  # s, low-pass time constant

    @classmethod
    def from_config(cls) -> ActiveSpineGains:
        """The tuned gains recorded in configs/spine_conditions.yaml."""
        from cat01.config import REPO_ROOT, load_yaml

        cfg = load_yaml(REPO_ROOT / "configs" / "spine_conditions.yaml")
        return cls(**cfg["conditions"]["active"]["scripted_gains"])


class SpineController:
    """Returns (yaw, pitch) spine targets for a given condition."""

    def __init__(self, spec: RobotSpec, condition: str, gains: ActiveSpineGains | None = None):
        self.condition = condition
        self.gains = gains or ActiveSpineGains.from_config()
        yaw_j, pitch_j = spec.spine_joints
        self.lo = np.array([yaw_j.lower, pitch_j.lower]) * 0.9
        self.hi = np.array([yaw_j.upper, pitch_j.upper]) * 0.9
        self._y = np.zeros(2)

    def reset(self) -> None:
        self._y[:] = 0.0

    def targets(self, state: RobotState, cmd: Command, dt: float) -> np.ndarray:
        if self.condition != "active":
            return np.zeros(2)
        g = self.gains
        v_err_y = state.base_lin_vel_b[1] - cmd.vy
        raw = np.array(
            [
                g.k_turn * cmd.yaw_rate + g.k_lat * v_err_y,
                -g.k_pitch_rate * state.base_ang_vel_b[1],
            ]
        )
        raw = np.clip(raw, self.lo, self.hi)
        alpha = dt / (g.tau_filter + dt)
        self._y += alpha * (raw - self._y)
        return self._y.copy()
