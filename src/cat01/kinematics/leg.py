"""Forward/inverse kinematics of one 3-DOF CAT-01 leg (pure NumPy).

Conventions (full explanation with diagrams: docs/kinematics.md)
-----------------------------------------------------------------
* Positions are in the **hip frame**: origin on the ab/ad axis, axes parallel
  to the body segment the leg is mounted on (x forward, y left, z up).
* Joint order: ``q = [hip_abad, hip_flex, knee]`` in radians.
* Zero pose: leg hangs straight down, offset sideways by ``side * hip_offset``
  (side = +1 for left legs, -1 for right legs).
* ab/ad rotates about +x; hip-flex and knee rotate about +y (right-hand rule),
  so a positive hip-flex swings the foot *backward*.
* Knee direction: ``knee < 0`` puts the knee vertex behind the hip-foot line
  ("backward"); ``knee > 0`` puts it in front ("forward").
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cat01.config import RobotSpec

MIN_KNEE_BEND = 0.3  # rad; matches the knee joint limit closest to straight


class UnreachableError(ValueError):
    """Requested foot position is outside the leg's workspace."""


@dataclass(frozen=True)
class LegGeometry:
    thigh: float
    shank: float
    hip_offset: float  # lateral distance ab/ad axis -> leg plane (always > 0)
    side: int  # +1 left, -1 right
    knee_sign: int  # -1 backward-pointing knee, +1 forward-pointing knee

    @classmethod
    def from_spec(cls, spec: RobotSpec, leg_name: str) -> LegGeometry:
        """Build the geometry for e.g. ``"front_left"`` from the robot spec."""
        end, side = leg_name.split("_")
        direction = spec.legs.knee_direction[end]
        return cls(
            thigh=spec.legs.thigh_length,
            shank=spec.legs.shank_length,
            hip_offset=spec.legs.hip_offset_y,
            side=1 if side == "left" else -1,
            knee_sign=-1 if direction == "backward" else 1,
        )


def _rot_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _sagittal(geo: LegGeometry, q_flex: float, q_knee: float) -> tuple[np.ndarray, np.ndarray]:
    """Knee and foot (x, z) in the leg plane, before ab/ad.

    Rotating the downward vector (0, -L) by angle a about +y gives
    (-L sin a, -L cos a). The shank's absolute angle is hip + knee.
    """
    knee = np.array([-geo.thigh * np.sin(q_flex), -geo.thigh * np.cos(q_flex)])
    a = q_flex + q_knee
    foot = knee + np.array([-geo.shank * np.sin(a), -geo.shank * np.cos(a)])
    return knee, foot


def forward(geo: LegGeometry, q: np.ndarray) -> np.ndarray:
    """Foot position (3,) in the hip frame for joint angles q = (abad, flex, knee)."""
    q1, q2, q3 = q
    _, (x, z) = _sagittal(geo, q2, q3)
    return _rot_x(q1) @ np.array([x, geo.side * geo.hip_offset, z])


def knee_position(geo: LegGeometry, q: np.ndarray) -> np.ndarray:
    """Knee joint position (3,) in the hip frame — used for clearance checks."""
    q1, q2, q3 = q
    (x, z), _ = _sagittal(geo, q2, q3)
    return _rot_x(q1) @ np.array([x, geo.side * geo.hip_offset, z])


def inverse(geo: LegGeometry, foot: np.ndarray, clamp: bool = False) -> np.ndarray:
    """Joint angles reaching ``foot`` (hip frame), on this leg's knee branch.

    Three steps, each a small geometry problem:

    1. **ab/ad** — look at the leg from the front (y-z plane). The leg plane
       sits ``hip_offset`` to the side, so the foot lies on a circle of radius
       r = |(y, z)|. The leg's own "down" component is -sqrt(r^2 - d^2). q1 is
       the angle that rotates (side*d, down) onto (y, z).
    2. **knee** — law of cosines on the thigh-shank triangle gives cos(q3).
       The sign picks the backward or forward knee solution.
    3. **hip-flex** — direction to the foot, corrected by the angle the
       shank adds.

    ``clamp=True`` (used by controllers) never raises for a too-far target:
    the knee is limited to at least ``MIN_KNEE_BEND`` and the foot lands on the
    edge of the workspace in the requested direction.

    Limitation: step 1 assumes the foot is *below* the hip in the leg plane
    (``z_leg < 0``), which is always true when walking. A foot folded above
    the hip has a second ab/ad solution (rotated ~180 deg) that this solver
    will not return. Use ``foot_below_hip`` to check.
    """
    x, y, z = foot
    d = geo.hip_offset
    r2 = y * y + z * z
    if r2 < d * d:
        raise UnreachableError(f"foot {foot} is inside the hip offset circle")
    z_leg = -np.sqrt(r2 - d * d)
    q1 = np.arctan2(z, y) - np.arctan2(z_leg, geo.side * d)
    q1 = (q1 + np.pi) % (2 * np.pi) - np.pi  # wrap to [-pi, pi)

    l1, l2 = geo.thigh, geo.shank
    cos_q3 = (x * x + z_leg * z_leg - l1 * l1 - l2 * l2) / (2 * l1 * l2)
    if clamp:
        cos_q3 = min(cos_q3, np.cos(MIN_KNEE_BEND))
    if not -1.0 - 1e-12 <= cos_q3 <= 1.0 + 1e-12:
        raise UnreachableError(f"foot {foot} is out of reach")
    q3 = geo.knee_sign * np.arccos(np.clip(cos_q3, -1.0, 1.0))

    beta = np.arctan2(-x, -z_leg)  # foot direction measured from straight down
    q2 = beta - np.arctan2(l2 * np.sin(q3), l1 + l2 * np.cos(q3))
    return np.array([q1, q2, q3])


def foot_below_hip(geo: LegGeometry, q: np.ndarray) -> bool:
    """True if, in the leg plane, the foot is below the hip (the IK's domain)."""
    _, (_, z) = _sagittal(geo, q[1], q[2])
    return bool(z < 0)


def jacobian(geo: LegGeometry, q: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """3x3 foot Jacobian d(foot)/dq by central differences.

    Column j says how the foot moves per radian of joint j. Numerical
    differentiation is accurate to ~1e-10 here and impossible to get wrong by
    a sign; an analytic version can replace it later if speed matters.
    """
    q = np.asarray(q, dtype=float)
    J = np.zeros((3, 3))
    for j in range(3):
        dq = np.zeros(3)
        dq[j] = eps
        J[:, j] = (forward(geo, q + dq) - forward(geo, q - dq)) / (2 * eps)
    return J


def static_torques(geo: LegGeometry, q: np.ndarray, foot_force: np.ndarray) -> np.ndarray:
    """Joint torques needed to push on the ground with ``foot_force`` (N).

    The principle of virtual work gives tau = J^T F: a small joint motion dq
    moves the foot by J dq, so the work tau.dq must equal F.(J dq).
    ``foot_force`` is the force the foot applies TO the ground (to carry the
    body's weight it points down).
    """
    return jacobian(geo, q).T @ np.asarray(foot_force, dtype=float)
