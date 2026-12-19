"""Scripted (non-learned) gait generator — the conventional baseline.

How it works
------------
A gait is a repeating cycle with phase phi in [0, 1). Each leg has a phase
*offset*: in a trot, diagonal legs share an offset; in a walk, the four legs
are spread a quarter-cycle apart. A leg's local phase decides what it does:

* **stance** (the first ``duty`` fraction of its cycle): the foot is on the
  ground and slides backward relative to the hip, which pushes the body
  forward — like a treadmill under each leg;
* **swing** (the rest): the foot lifts on a sine arc and moves forward to
  its next touchdown point.

How far the foot slides is the *stride*: the leg's ground velocity multiplied
by how long the foot is on the ground. Turning is the same idea per leg: a
body yaw rate omega adds ``omega x r_hip`` to each hip's velocity, so outer
legs take longer strides than inner legs.

Foot targets are computed in each hip's frame and converted to joint angles
with the analytic IK from ``cat01.kinematics.leg``.

The only feedback is optional **Raibert foot placement**: during swing, the
touchdown point is shifted by ``k * (v_measured - v_commanded)`` — if the body
is being pushed sideways, the swing feet land further that way and catch it.
This is the classic conventional-control answer to pushes (Raibert, 1986), so
the spine comparison is against a reasonable baseline, not a strawman.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from cat01.config import RobotSpec
from cat01.kinematics import leg as legk
from cat01.kinematics.body import hip_in_segment

GAIT_OFFSETS = {
    # leg order: front_left, front_right, rear_left, rear_right
    "trot": (0.0, 0.5, 0.5, 0.0),  # diagonal pairs together
    "walk": (0.0, 0.5, 0.75, 0.25),  # lateral sequence: FL, RR, FR, RL
    "stand": (0.0, 0.0, 0.0, 0.0),
}


@dataclass
class GaitParams:
    gait: str = "trot"
    frequency: float = 2.5  # cycles per second
    duty: float = 0.55  # fraction of the cycle each foot is on the ground
    step_height: float = 0.025  # m, swing apex above the stance height
    max_stride: float = 0.06  # m, clip to stay well inside the workspace
    raibert_gain: float = 0.0  # s; foot-placement feedback on velocity error (0 = open loop)

    @classmethod
    def from_config(cls, cfg: dict, gait: str) -> GaitParams:
        if gait == "stand":
            return cls(gait="stand")
        g = cfg[gait]
        return cls(
            gait,
            g["frequency_hz"],
            g["duty_factor"],
            g["step_height"],
            g.get("max_stride", 0.06),
            g.get("raibert_gain", 0.0),
        )


@dataclass
class Command:
    vx: float = 0.0  # m/s forward (negative = reverse)
    vy: float = 0.0  # m/s left
    yaw_rate: float = 0.0  # rad/s, positive = turn left
    height: float | None = None  # stance height (m); None = nominal
    gait: str = "trot"

    @property
    def moving(self) -> bool:
        return abs(self.vx) > 1e-4 or abs(self.vy) > 1e-4 or abs(self.yaw_rate) > 1e-4


@dataclass
class GaitGenerator:
    spec: RobotSpec
    params: dict[str, GaitParams] = field(default_factory=dict)
    phase: float = 0.0

    def __post_init__(self):
        self.geoms = [legk.LegGeometry.from_spec(self.spec, n) for n in self.spec.legs.names]
        self.hips = [hip_in_segment(self.spec, n) for n in self.spec.legs.names]
        self.params.setdefault("stand", GaitParams(gait="stand"))
        self.params.setdefault("trot", GaitParams())
        self.params.setdefault("walk", GaitParams("walk", 1.2, 0.75, 0.02))

    def reset(self) -> None:
        self.phase = 0.0

    def foot_targets(
        self,
        cmd: Command,
        dt: float,
        v_measured: np.ndarray | None = None,
        spine_yaw: float = 0.0,
    ) -> np.ndarray:
        """Advance the cycle by ``dt`` and return (4, 3) foot positions in hip frames.

        ``v_measured``: base (x, y) velocity in the base frame, for foot placement.
        ``spine_yaw``: measured spine yaw (rad). Only used when ``spine_aware`` is on: the
        front hips sit on a segment that is rotated by this angle relative to the base
        (rear) frame in which the command is given, so their strides are computed for where
        the hips really are and expressed in the rotated frame.
        """
        h = cmd.height if cmd.height is not None else self.spec.legs.nominal_stance_height
        gait = cmd.gait if (cmd.moving or self._keep_stepping(cmd, v_measured)) else "stand"
        p = self.params[gait]
        feet = np.zeros((4, 3))
        if gait == "stand":
            self.phase = 0.0
            for i, geo in enumerate(self.geoms):
                feet[i] = (0.0, geo.side * geo.hip_offset, -h)
            return feet

        self.phase = (self.phase + p.frequency * dt) % 1.0
        t_stance = p.duty / p.frequency
        correction = np.zeros(2)
        if v_measured is not None and p.raibert_gain > 0:
            err = np.asarray(v_measured[:2]) - np.array([cmd.vx, cmd.vy])
            correction = np.clip(p.raibert_gain * err, -p.max_stride, p.max_stride)
        for i, (geo, hip) in enumerate(zip(self.geoms, self.hips, strict=True)):
            # ground velocity this leg must produce (body velocity + omega x r)
            v = np.array([cmd.vx - cmd.yaw_rate * hip[1], cmd.vy + cmd.yaw_rate * hip[0]])
            leg_correction = correction
            if self.spine_aware and hip[0] > 0 and spine_yaw != 0.0:
                c, s = np.cos(spine_yaw), np.sin(spine_yaw)
                to_front = np.array([[c, s], [-s, c]])  # base frame -> front-segment frame
                r = np.array([c * hip[0] - s * hip[1], s * hip[0] + c * hip[1]])  # hip, base frame
                v = to_front @ np.array(
                    [cmd.vx - cmd.yaw_rate * r[1], cmd.vy + cmd.yaw_rate * r[0]]
                )
                leg_correction = to_front @ correction
            stride = v * t_stance
            norm = np.linalg.norm(stride)
            if norm > p.max_stride:
                stride *= p.max_stride / norm
            local = (self.phase + GAIT_OFFSETS[gait][i]) % 1.0
            neutral = np.array([0.0, geo.side * geo.hip_offset])
            if local < p.duty:  # stance: slide from front to back
                s = local / p.duty
                xy = neutral + stride * (0.5 - s)
                z = -h
            else:  # swing: lift and return to the front
                s = (local - p.duty) / (1.0 - p.duty)
                smooth = 0.5 * (1.0 - np.cos(np.pi * s))
                xy = neutral + stride * (smooth - 0.5) + leg_correction * smooth
                z = -h + p.step_height * np.sin(np.pi * s)
            feet[i] = (xy[0], xy[1], z)
        return feet

    stepping_threshold: float = 0.08  # m/s: step in place if pushed faster than this
    spine_aware: bool = False  # see foot_targets(spine_yaw=...)

    def _keep_stepping(self, cmd: Command, v_measured: np.ndarray | None) -> bool:
        """With feedback on, a standing robot that gets pushed starts stepping."""
        if v_measured is None or self.params[cmd.gait].raibert_gain <= 0:
            return False
        return float(np.linalg.norm(v_measured[:2])) > self.stepping_threshold

    def joint_targets(
        self,
        cmd: Command,
        dt: float,
        v_measured: np.ndarray | None = None,
        spine_yaw: float = 0.0,
    ) -> np.ndarray:
        """(12,) leg joint targets, legs in spec order, joints (abad, flex, knee)."""
        feet = self.foot_targets(cmd, dt, v_measured, spine_yaw)
        return np.concatenate(
            [legk.inverse(g, f, clamp=True) for g, f in zip(self.geoms, feet, strict=True)]
        )

    def in_stance(self, cmd: Command) -> np.ndarray:
        """(4,) bool: which feet the generator currently expects on the ground."""
        gait = cmd.gait if cmd.moving else "stand"
        if gait == "stand":
            return np.ones(4, dtype=bool)
        duty = self.params[gait].duty
        return np.array([((self.phase + o) % 1.0) < duty for o in GAIT_OFFSETS[gait]])
