"""Simulator-independent robot state — what every controller sees.

The MuJoCo backend (and later the Isaac Lab backend) fill in a ``RobotState``;
controllers and metrics only ever read this. That keeps the interesting
logic pure Python and lets the same controller run in both simulators.

Joint arrays are always 14 long in canonical order
(``cat01.description.joints.joint_names``: spine yaw, spine pitch, then
FL, FR, RL, RR x (abad, flex, knee)). In the rigid-body condition the two
spine entries are simply zero.

The "base" is the root link, i.e. the rear segment (where IMU #2 sits).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class RobotState:
    t: float
    q: np.ndarray  # (14,) joint positions, rad
    qd: np.ndarray  # (14,) joint velocities, rad/s
    tau: np.ndarray  # (14,) applied joint torques, N·m
    base_pos: np.ndarray  # (3,) world position of the root, m
    base_quat: np.ndarray  # (4,) world orientation (w, x, y, z)
    base_lin_vel_b: np.ndarray  # (3,) linear velocity in the base frame, m/s
    base_ang_vel_b: np.ndarray  # (3,) angular velocity in the base frame, rad/s
    projected_gravity_b: np.ndarray  # (3,) unit gravity direction in the base frame
    foot_contact: np.ndarray  # (4,) bool, FL FR RL RR

    @property
    def roll(self) -> float:
        g = self.projected_gravity_b
        return math.atan2(-g[1], -g[2])

    @property
    def pitch(self) -> float:
        """Positive = nose down (rotation about +y)."""
        g = self.projected_gravity_b
        return math.atan2(g[0], -g[2])

    @property
    def tilt(self) -> float:
        """Angle between the base's z axis and world up, rad."""
        return math.acos(float(np.clip(-self.projected_gravity_b[2], -1.0, 1.0)))
