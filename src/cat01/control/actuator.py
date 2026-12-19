"""Actuator model parameters and a stability check for explicit PD control.

Why this exists
---------------
Isaac Lab's ``DCMotor`` actuator is *explicit*: every physics step it computes
``tau = kp * (q_target - q) - kd * qdot``, clips it to the motor's torque-speed
curve, and hands the torque to the solver. An explicit controller is only
stable if the time step is small relative to the joint's dynamics:

    a = kp / I,  b = kd / I       (I = inertia felt by the joint)

With semi-implicit Euler integration, one step maps (x, v) -> (x', v'):

    v' = (1 - b dt) v - a dt x
    x' = x + dt v'

The joint is stable iff both eigenvalues of that 2x2 map have magnitude < 1.

CAT-01's links are tiny (a shank is ~4e-5 kg m^2 about the knee), so
``kd * dt / I`` is far above 2 and the controller explodes. Real servos don't,
because their gearbox reflects the motor rotor inertia to the joint
multiplied by the gear ratio squared (the *armature*), which dominates the link
inertia. Modelling armature is therefore both necessary and more realistic.

All values here are estimates to be refined in Milestone 4 (simulation) and
Milestone 11 (system identification on hardware).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cat01.config import RobotSpec


@dataclass(frozen=True)
class PDGains:
    kp: float  # N·m/rad
    kd: float  # N·m·s/rad
    armature: float  # kg·m^2, reflected rotor inertia added at the joint


def gains_from_config(sim_cfg: dict) -> PDGains:
    a = sim_cfg["actuators"]
    return PDGains(float(a["kp"]), float(a["kd"]), float(a["armature"]))


def spine_gains_from_config(sim_cfg: dict) -> PDGains:
    """Gains of the two spine joints: ``actuators.spine`` if given, else the shared gains."""
    a = sim_cfg["actuators"]
    s = a.get("spine") or {}
    return PDGains(float(s.get("kp", a["kp"])), float(s.get("kd", a["kd"])), float(a["armature"]))


def link_inertia_about_joints(spec: RobotSpec) -> dict[str, float]:
    """Rough inertia (kg·m^2) each joint type must swing, links only.

    Point-mass / thin-rod approximations at the nominal stance — good to a
    factor of ~2, which is enough for a stability margin check.
    """
    legs = spec.legs
    l1, l2 = legs.thigh_length, legs.shank_length
    m_hip, m_thigh, m_shank = (spec.link_mass(k) for k in ("hip", "thigh", "shank"))
    knee = m_shank * l2**2 / 3  # rod about its end
    hip_flex = m_thigh * (0.3 * l1) ** 2 + m_shank * (l1**2 + l2**2) / 2
    reach = np.hypot(legs.hip_offset_y, legs.nominal_stance_height / 2)
    hip_abad = (m_hip + m_thigh + m_shank) * reach**2
    front_half = spec.link_mass("front_segment") + spec.link_mass("head") + 2 * spec.leg_mass
    lever = spec.spine_gap / 2 + spec.front_segment.length / 2
    spine = front_half * lever**2
    return {"knee": knee, "hip_flex": hip_flex, "hip_abad": hip_abad, "spine": spine}


def spectral_radius(kp: float, kd: float, inertia: float, dt: float) -> float:
    """Largest |eigenvalue| of one explicit-PD + semi-implicit Euler step (< 1 = stable)."""
    a, b = kp / inertia, kd / inertia
    step = np.array([[1 - a * dt * dt, dt * (1 - b * dt)], [-a * dt, 1 - b * dt]])
    return float(np.max(np.abs(np.linalg.eigvals(step))))


def stability_report(spec: RobotSpec, gains: PDGains, dt: float) -> dict[str, dict[str, float]]:
    """Per joint type: inertia with/without armature and the resulting spectral radius."""
    out = {}
    for joint, inertia in link_inertia_about_joints(spec).items():
        total = inertia + gains.armature
        out[joint] = {
            "link_inertia": inertia,
            "rho_without_armature": spectral_radius(gains.kp, gains.kd, inertia, dt),
            "rho_with_armature": spectral_radius(gains.kp, gains.kd, total, dt),
            "damping_ratio": gains.kd / (2 * np.sqrt(gains.kp * total)),
        }
    return out


def dc_motor_torque(
    q: np.ndarray,
    qd: np.ndarray,
    q_target: np.ndarray,
    kp: np.ndarray | float,
    kd: np.ndarray | float,
    stall_torque: np.ndarray | float,
    max_velocity: np.ndarray | float,
    effort_limit: np.ndarray | float | None = None,
) -> np.ndarray:
    """PD torque clipped by a linear DC-motor torque-speed curve.

    Mirrors Isaac Lab's ``DCMotor`` so controllers behave the same in MuJoCo
    and Isaac Lab:

        tau_max(qd) = clip(stall * (1 - qd / qd_max), -inf, limit)
        tau_min(qd) = clip(stall * (-1 - qd / qd_max), -limit, +inf)

    Intuition: a motor spinning forward at full no-load speed has no torque
    left to push forward, but can brake with up to 2x stall (it's being
    back-driven). ``effort_limit`` defaults to the stall torque.
    """
    limit = stall_torque if effort_limit is None else effort_limit
    tau = kp * (q_target - q) - kd * qd
    ratio = qd / max_velocity
    tau_max = np.minimum(stall_torque * (1.0 - ratio), limit)
    tau_min = np.maximum(stall_torque * (-1.0 - ratio), -limit)
    return np.clip(tau, tau_min, tau_max)
