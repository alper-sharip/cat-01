import re

import numpy as np
import pytest

from cat01.config import REPO_ROOT, load_robot_spec, load_yaml
from cat01.control import actuator
from cat01.description import joints, urdf

SPEC = load_robot_spec()
SIM = load_yaml(REPO_ROOT / "configs" / "simulation.yaml")


def test_joint_names_match_the_urdf_exactly():
    import xml.etree.ElementTree as ET

    root = ET.parse(urdf.DEFAULT_URDF).getroot()
    in_urdf = {j.get("name") for j in root.iter("joint") if j.get("type") == "revolute"}
    assert set(joints.joint_names(SPEC)) == in_urdf
    assert len(joints.joint_names(SPEC)) == 14


def test_default_pose_covers_every_joint_and_respects_limits():
    pose = joints.default_joint_positions(SPEC)
    assert set(pose) == set(joints.joint_names(SPEC))
    import xml.etree.ElementTree as ET

    root = ET.parse(urdf.DEFAULT_URDF).getroot()
    for j in root.iter("joint"):
        lim = j.find("limit")
        if lim is None:
            continue
        assert float(lim.get("lower")) <= pose[j.get("name")] <= float(lim.get("upper")), j.get(
            "name"
        )


def test_actuator_group_regexes_cover_each_joint_exactly_once():
    names = joints.joint_names(SPEC)
    hits = dict.fromkeys(names, 0)
    for group in joints.actuator_groups(SPEC).values():
        for expr in group.joint_names_expr:
            for n in names:
                if re.fullmatch(expr, n):
                    hits[n] += 1
    assert all(v == 1 for v in hits.values()), hits


def test_standing_height_includes_foot_radius():
    assert joints.standing_root_height(SPEC) == pytest.approx(0.11 + 0.008)


def test_spectral_radius_basic_cases():
    assert actuator.spectral_radius(kp=0.0, kd=0.0, inertia=1.0, dt=0.01) == pytest.approx(1.0)
    assert actuator.spectral_radius(kp=1.0, kd=0.5, inertia=1.0, dt=0.01) < 1.0
    assert actuator.spectral_radius(kp=1.0, kd=1000.0, inertia=1.0, dt=0.01) > 1.0


def test_configured_gains_are_stable_on_every_joint():
    gains = actuator.gains_from_config(SIM)
    report = actuator.stability_report(SPEC, gains, SIM["physics"]["dt"])
    for joint, r in report.items():
        assert r["rho_with_armature"] < 0.98, joint


def test_without_armature_the_light_leg_joints_would_explode():
    """Record of the M3 finding: armature is what makes explicit PD stable."""
    gains = actuator.gains_from_config(SIM)
    report = actuator.stability_report(SPEC, gains, SIM["physics"]["dt"])
    assert report["knee"]["rho_without_armature"] > 1.0
    assert report["hip_flex"]["rho_without_armature"] > 1.0


def test_standing_knee_sag_is_small():
    """kp chosen so standing torque causes ~1 deg of position error."""
    from cat01.description import budget

    stand = next(r for r in budget.torque_table(SPEC) if r.case.name == "stand")
    sag = stand.knee_torque / actuator.gains_from_config(SIM).kp
    assert np.degrees(sag) < 2.0


def test_dc_motor_torque_follows_torque_speed_curve():
    f = actuator.dc_motor_torque
    # at rest, a big error saturates at stall
    assert f(0.0, 0.0, 10.0, 8.0, 0.2, 1.5, 6.0) == pytest.approx(1.5)
    # spinning forward at half speed: only half the forward torque is left
    assert f(0.0, 3.0, 10.0, 8.0, 0.0, 1.5, 6.0) == pytest.approx(0.75)
    # at no-load speed nothing is left to push forward
    assert f(0.0, 6.0, 10.0, 8.0, 0.0, 1.5, 6.0) == pytest.approx(0.0)
    # braking while spinning forward is limited by the effort limit (stall)
    assert f(0.0, 3.0, -10.0, 8.0, 0.0, 1.5, 6.0) == pytest.approx(-1.5)
    # small errors are plain PD
    assert f(0.0, 0.0, 0.01, 8.0, 0.2, 1.5, 6.0) == pytest.approx(0.08)


def test_robot_state_angles():
    from cat01.sensors.state import RobotState

    z = np.zeros(14)
    s = RobotState(
        0.0,
        z,
        z,
        z,
        np.zeros(3),
        np.array([1.0, 0, 0, 0]),
        np.zeros(3),
        np.zeros(3),
        np.array([np.sin(0.1), 0.0, -np.cos(0.1)]),
        np.zeros(4, bool),
    )
    assert s.pitch == pytest.approx(0.1)
    assert s.roll == pytest.approx(0.0)
    assert s.tilt == pytest.approx(0.1)
