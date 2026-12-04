"""Whole-body kinematics: spine transform, hip/knee/foot positions, clearances.

Frame: the **root frame** is attached to the rear segment, origin at the
spine joint centre (x forward, y left, z up). The front segment is reached
through ``Rz(spine_yaw) @ Ry(spine_pitch)``. Positive pitch tips the front
segment nose-down, i.e. the back arches up (flexion).
"""

from __future__ import annotations

import itertools

import numpy as np

from cat01.config import RobotSpec
from cat01.kinematics import leg as legk

FRONT_LEGS = ("front_left", "front_right")


def rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def front_rotation(yaw: float, pitch: float) -> np.ndarray:
    """Orientation of the front segment in the root (rear-segment) frame."""
    return rot_z(yaw) @ rot_y(pitch)


def hip_in_segment(spec: RobotSpec, leg_name: str) -> np.ndarray:
    """Hip (ab/ad axis) position in its own segment's frame, spine straight."""
    end, side = leg_name.split("_")
    x = spec.legs.hip_spacing_x / 2 * (1 if end == "front" else -1)
    y = spec.legs.hip_spacing_y / 2 * (1 if side == "left" else -1)
    return np.array([x, y, 0.0])


def _to_root(spec: RobotSpec, leg_name: str, p_hip: np.ndarray, spine: np.ndarray) -> np.ndarray:
    p_seg = hip_in_segment(spec, leg_name) + p_hip
    if leg_name in FRONT_LEGS:
        return front_rotation(*spine) @ p_seg
    return p_seg


def foot_positions(spec: RobotSpec, q_legs: np.ndarray, spine: np.ndarray) -> np.ndarray:
    """(4, 3) foot positions in the root frame. ``q_legs`` is (4, 3), legs in spec order."""
    out = []
    for name, q in zip(spec.legs.names, q_legs, strict=True):
        geo = legk.LegGeometry.from_spec(spec, name)
        out.append(_to_root(spec, name, legk.forward(geo, q), spine))
    return np.array(out)


def knee_positions(spec: RobotSpec, q_legs: np.ndarray, spine: np.ndarray) -> np.ndarray:
    out = []
    for name, q in zip(spec.legs.names, q_legs, strict=True):
        geo = legk.LegGeometry.from_spec(spec, name)
        out.append(_to_root(spec, name, legk.knee_position(geo, q), spine))
    return np.array(out)


def nominal_stance(spec: RobotSpec) -> np.ndarray:
    """(4, 3) joint angles with every foot directly below its leg plane at stance height."""
    h = spec.legs.nominal_stance_height
    q = []
    for name in spec.legs.names:
        geo = legk.LegGeometry.from_spec(spec, name)
        q.append(legk.inverse(geo, np.array([0.0, geo.side * geo.hip_offset, -h])))
    return np.array(q)


# ---------------------------------------------------------------------------
# Clearance checks (geometry sanity before we ever open a simulator)
# ---------------------------------------------------------------------------


def _box_surface_points(center_x, length, width, height, per_edge: int = 45) -> np.ndarray:
    """Corners plus points along all 12 edges of an axis-aligned box.

    Corners alone are not enough: two boxes can interpenetrate edge-to-edge
    with every corner outside the other box (Milestone 4 found exactly this).
    If two convex boxes intersect, some *edge* of one is inside the other, so
    dense edge samples catch it; resolution is (edge length / per_edge).
    """
    half = np.array([length, width, height]) / 2
    centre = np.array([center_x, 0.0, 0.0])
    corners = np.array(list(itertools.product((-1, 1), repeat=3)), dtype=float)
    pts = [corners]
    t = np.linspace(-1, 1, per_edge)
    for axis in range(3):
        others = [a for a in range(3) if a != axis]
        for s1, s2 in itertools.product((-1, 1), repeat=2):
            e = np.zeros((per_edge, 3))
            e[:, axis] = t
            e[:, others[0]] = s1
            e[:, others[1]] = s2
            pts.append(e)
    return centre + np.vstack(pts) * half


def segment_clearance(spec: RobotSpec, yaw: float, pitch: float) -> float:
    """Approximate signed gap (m) between the two body boxes; negative = overlap.

    Checks corner + edge samples of each box against the other box. Verified
    against MuJoCo's exact convex distance in tests/mujoco/.
    """
    g = spec.spine_gap / 2
    fs, rs = spec.front_segment, spec.rear_segment
    front = _box_surface_points(g + fs.length / 2, fs.length, fs.width, fs.height)
    rear = _box_surface_points(-(g + rs.length / 2), rs.length, rs.width, rs.height)
    R = front_rotation(yaw, pitch)

    def depth_outside(points: np.ndarray, cx: float, box) -> float:
        # Distance outside an axis-aligned box (negative = inside, by the
        # shallowest face). Returns the minimum over the points.
        half = np.array([box.length / 2, box.width / 2, box.height / 2])
        d = np.abs(points - np.array([cx, 0, 0])) - half
        outside = np.linalg.norm(np.maximum(d, 0), axis=1)
        inside = np.minimum(d.max(axis=1), 0)
        return float(np.min(outside + inside))

    a = depth_outside((R @ front.T).T, -(g + rs.length / 2), rs)
    # rear points expressed in the front segment's frame
    b = depth_outside((R.T @ rear.T).T, g + fs.length / 2, fs)
    return min(a, b)


def min_segment_clearance(spec: RobotSpec, steps: int = 9) -> tuple[float, float, float]:
    """Worst segment clearance over a grid spanning the spine limits.

    Returns (clearance, yaw, pitch) at the worst point.
    """
    yaw_j, pitch_j = spec.spine_joints
    worst = (np.inf, 0.0, 0.0)
    for yaw in np.linspace(yaw_j.lower, yaw_j.upper, steps):
        for pitch in np.linspace(pitch_j.lower, pitch_j.upper, steps):
            c = segment_clearance(spec, yaw, pitch)
            if c < worst[0]:
                worst = (c, float(yaw), float(pitch))
    return worst


def knee_gap(spec: RobotSpec, spine: np.ndarray, q_legs: np.ndarray | None = None) -> float:
    """Smallest front-knee to rear-knee distance (same side) in the root frame."""
    q_legs = nominal_stance(spec) if q_legs is None else q_legs
    k = dict(zip(spec.legs.names, knee_positions(spec, q_legs, spine), strict=True))
    return float(min(np.linalg.norm(k[f"front_{s}"] - k[f"rear_{s}"]) for s in ("left", "right")))
