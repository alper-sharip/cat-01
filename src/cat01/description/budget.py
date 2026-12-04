"""First-order mass, centre-of-mass and torque budget for CAT-01.

These are back-of-envelope engineering checks, NOT simulation results. They
answer "is this design obviously impossible?" before we spend GPU hours.
Each function documents the simplifying assumptions it makes, so you can see
exactly where the numbers could be wrong.

Run it:  ``cat01-budget``  (or ``python -m cat01.description.budget``)
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

from cat01.config import DEFAULT_ROBOT_CONFIG, RobotSpec, load_robot_spec

# ---------------------------------------------------------------------------
# Mass distribution
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MassReport:
    total: float
    front_half: float  # front segment + head + 2 front legs
    rear_half: float  # rear segment + 2 rear legs
    com_x: float  # CoM along body x, measured from the spine joint (m)
    actuator_fraction: float


def mass_report(spec: RobotSpec) -> MassReport:
    """Split the robot at the spine and locate the centre of mass along x.

    Assumptions: each segment's mass sits at its geometric centre; the head
    sits just ahead of the front segment; each leg's mass is lumped at its hip.
    Good enough to see whether the CoM is near the middle of the support
    polygon, which is what matters for static stability.
    """
    half_gap = spec.spine_gap / 2
    x_front = half_gap + spec.front_segment.length / 2
    x_rear = -(half_gap + spec.rear_segment.length / 2)
    x_head = half_gap + spec.front_segment.length + spec.head.length / 2
    x_hip = spec.legs.hip_spacing_x / 2

    m_front = spec.link_mass("front_segment")
    m_rear = spec.link_mass("rear_segment")
    m_head = spec.link_mass("head")
    m_cross = spec.link_mass("spine_cross")  # sits at the joint (x = 0), moves with front
    m_leg = spec.leg_mass

    total = spec.total_mass
    # Front legs sit at +x_hip and rear legs at -x_hip, so with equal leg
    # masses they cancel; written out so the cancellation is visible.
    moment = (
        m_front * x_front
        + m_rear * x_rear
        + m_head * x_head
        + 2 * m_leg * x_hip
        + 2 * m_leg * (-x_hip)
    )
    act_mass = sum(spec.actuators[j.actuator].mass for j in spec.spine_joints) + len(
        spec.legs.names
    ) * sum(spec.actuators[j.actuator].mass for j in spec.legs.joints)
    return MassReport(
        total=total,
        front_half=m_front + m_head + m_cross + 2 * m_leg,
        rear_half=m_rear + 2 * m_leg,
        com_x=moment / total,
        actuator_fraction=act_mass / total,
    )


# ---------------------------------------------------------------------------
# Joint torque in stance
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoadCase:
    name: str
    legs_in_contact: int
    dynamic_factor: float  # multiplier on static load for impacts/acceleration
    description: str


LOAD_CASES = (
    LoadCase("stand", 4, 1.0, "quiet standing, weight shared by 4 feet"),
    LoadCase("trot", 2, 1.0, "trot stance, weight on a diagonal pair"),
    LoadCase("trot_dynamic", 2, 2.0, "trot with ~2 g peak vertical force"),
    LoadCase("landing", 2, 3.0, "front-pair landing (cat-like) with ~3 g peak"),
)


@dataclass(frozen=True)
class TorqueRow:
    case: LoadCase
    foot_force: float  # N, vertical force per stance foot
    knee_torque: float  # N·m
    hip_torque: float  # N·m (from friction-limited horizontal force)
    knee_vs_continuous: float  # required / continuous rating (>1 = overheats)
    knee_vs_stall: float  # required / stall rating     (>1 = cannot hold)
    hip_vs_continuous: float  # hip-flex required / continuous rating


def knee_lever_arm(thigh: float, shank: float, height: float) -> float:
    """Horizontal distance from knee to foot when the foot is under the hip.

    Two-link leg in the sagittal plane, hip at (0, 0), foot at (0, -height).
    The law of cosines gives the thigh's angle from vertical, alpha; the knee
    then sits ``thigh * sin(alpha)`` in front of (or behind) the hip-foot
    line. A vertical ground force F creates a knee torque of F times that arm.
    """
    cos_alpha = (thigh**2 + height**2 - shank**2) / (2 * thigh * height)
    if not -1.0 <= cos_alpha <= 1.0:
        raise ValueError(f"height {height} is unreachable with links {thigh}, {shank}")
    return thigh * math.sqrt(1.0 - cos_alpha**2)


def torque_table(spec: RobotSpec, friction_coeff: float = 0.5) -> list[TorqueRow]:
    """Estimate knee and hip-flexion torque for each load case.

    Ignores leg inertia and assumes the foot is directly below the hip. Hip
    torque comes from the largest horizontal force friction allows
    (``mu * F``) acting at the stance height — a pessimistic push-off case.
    """
    legs = spec.legs
    arm = knee_lever_arm(legs.thigh_length, legs.shank_length, legs.nominal_stance_height)
    knee_act = spec.actuators[_joint(spec, "knee").actuator]
    hip_act = spec.actuators[_joint(spec, "hip_flex").actuator]
    weight = spec.total_mass * spec.gravity
    rows = []
    for case in LOAD_CASES:
        f = weight / case.legs_in_contact * case.dynamic_factor
        tau_knee = f * arm
        tau_hip = friction_coeff * f * legs.nominal_stance_height
        rows.append(
            TorqueRow(
                case,
                f,
                tau_knee,
                tau_hip,
                tau_knee / knee_act.continuous_torque,
                tau_knee / knee_act.stall_torque,
                tau_hip / hip_act.continuous_torque,
            )
        )
    return rows


def _joint(spec: RobotSpec, name: str):
    for j in spec.legs.joints + spec.spine_joints:
        if j.name == name:
            return j
    raise KeyError(name)


# ---------------------------------------------------------------------------
# Falling and spine timing (for the self-righting experiment)
# ---------------------------------------------------------------------------


def fall_time(height: float, g: float = 9.81) -> float:
    """Time to free-fall ``height`` metres from rest (no air drag): sqrt(2h/g)."""
    return math.sqrt(2.0 * height / g)


def height_for_fall_time(t: float, g: float = 9.81) -> float:
    """Drop height that gives ``t`` seconds of free fall: g t^2 / 2."""
    return 0.5 * g * t * t


def spine_sweep_time(spec: RobotSpec) -> dict[str, float]:
    """Time for each spine joint to travel its full range at max speed.

    A lower bound — real motors must accelerate and are slower under load.
    """
    return {j.name: j.range / spec.actuators[j.actuator].max_velocity for j in spec.spine_joints}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def format_report(spec: RobotSpec) -> str:
    m = mass_report(spec)
    lines = [
        f"{spec.name} spec v{spec.spec_version} — first-order budget (NOT simulation results)",
        "",
        f"Degrees of freedom : {spec.num_dof} "
        f"({spec.num_leg_dof} leg + {spec.num_spine_dof} spine)",
        f"Total mass         : {m.total:.3f} kg  (actuators {m.actuator_fraction:.0%} of mass)",
        f"Front half / rear  : {m.front_half:.3f} / {m.rear_half:.3f} kg "
        f"(ratio {m.front_half / m.rear_half:.2f})",
        f"CoM x from spine   : {m.com_x * 1000:+.1f} mm (+ = forward)",
        "",
        f"Knee / hip torque at nominal stance (h = {spec.legs.nominal_stance_height:.3f} m):",
        f"  {'case':<14}{'F/foot N':>9}{'knee N·m':>10}{'hip N·m':>9}{'knee/cont':>11}"
        f"{'knee/stall':>11}{'hip/cont':>10}",
    ]
    for r in torque_table(spec):
        worst_cont = max(r.knee_vs_continuous, r.hip_vs_continuous)
        flag = (
            "  <-- knee exceeds stall"
            if r.knee_vs_stall > 1
            else ("  <-- above continuous rating" if worst_cont > 1 else "")
        )
        lines.append(
            f"  {r.case.name:<14}{r.foot_force:>9.2f}{r.knee_torque:>10.3f}{r.hip_torque:>9.3f}"
            f"{r.knee_vs_continuous:>11.2f}{r.knee_vs_stall:>11.2f}"
            f"{r.hip_vs_continuous:>10.2f}{flag}"
        )
    lines.append("  (hip = friction-limited push, mu=0.5; ratios > 1 OK briefly, not sustained)")
    lines += ["", "Free-fall time by drop height (no drag):"]
    for h in (0.3, 0.5, 0.75, 1.0, 1.5, 2.0):
        lines.append(f"  {h:>4.2f} m -> {fall_time(h, spec.gravity):.3f} s")
    lines += ["", "Spine full-range sweep at max speed (lower bound):"]
    for name, t in spine_sweep_time(spec).items():
        lines.append(f"  {name:<12} {t:.3f} s")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(DEFAULT_ROBOT_CONFIG))
    args = parser.parse_args(argv)
    print(format_report(load_robot_spec(args.config)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
