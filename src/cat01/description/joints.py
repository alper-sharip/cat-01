"""Joint naming, default pose and actuator groups — the contract between our
pure-Python code and the simulator.

The URDF generator, the Isaac Lab articulation config and (later) the gait
controllers all need to agree on joint names and order. They all get them
from here. Pure Python, so it is unit-tested on the Mac.
"""

from __future__ import annotations

from dataclasses import dataclass

from cat01.config import RobotSpec
from cat01.kinematics import body


def spine_joint_names(spec: RobotSpec) -> list[str]:
    return [j.name for j in spec.spine_joints]


def leg_joint_names(spec: RobotSpec) -> list[str]:
    """``{leg}_{joint}`` in leg order, joints in chain order (abad, flex, knee)."""
    return [f"{leg}_{j.name}" for leg in spec.legs.names for j in spec.legs.joints]


def joint_names(spec: RobotSpec) -> list[str]:
    """All 14 actuated joints: spine first, then legs. Our canonical order."""
    return spine_joint_names(spec) + leg_joint_names(spec)


def default_joint_positions(spec: RobotSpec) -> dict[str, float]:
    """Nominal standing pose: straight spine, feet under the hips."""
    q = body.nominal_stance(spec)
    pose = dict.fromkeys(spine_joint_names(spec), 0.0)
    for i, leg in enumerate(spec.legs.names):
        for k, j in enumerate(spec.legs.joints):
            pose[f"{leg}_{j.name}"] = float(q[i, k])
    return pose


def standing_root_height(spec: RobotSpec) -> float:
    """Height of the root (spine joint, = hip height) above ground when standing.

    Hips are at z = 0 in the body frame; feet are spheres whose *centre* is at
    stance height below the hip, so the root sits a foot-radius higher.
    """
    return spec.legs.nominal_stance_height + spec.legs.foot_radius


@dataclass(frozen=True)
class ActuatorGroup:
    joint_names_expr: list[str]  # regexes, as Isaac Lab expects
    stall_torque: float
    max_velocity: float


def actuator_groups(spec: RobotSpec) -> dict[str, ActuatorGroup]:
    """One group per actuator type in robot.yaml (e.g. leg_servo, spine_servo)."""
    groups: dict[str, list[str]] = {}
    for j in spec.spine_joints:
        groups.setdefault(j.actuator, []).append(j.name)
    for j in spec.legs.joints:
        groups.setdefault(j.actuator, []).append(f".*_{j.name}")
    return {
        name: ActuatorGroup(
            exprs, spec.actuators[name].stall_torque, spec.actuators[name].max_velocity
        )
        for name, exprs in groups.items()
    }
