"""The URDF must be fresh, well-formed and physically sensible."""

import xml.etree.ElementTree as ET

import numpy as np
import pytest

from cat01.config import load_robot_spec
from cat01.description import urdf

SPEC = load_robot_spec()
ROOT = ET.fromstring(urdf.urdf_string(SPEC).split("\n", 2)[2])


def test_committed_urdf_is_up_to_date():
    assert urdf.DEFAULT_URDF.read_text(encoding="utf-8") == urdf.urdf_string(SPEC), (
        "assets/robot/cat01.urdf is stale: run `cat01-urdf`"
    )


def test_has_14_actuated_joints_with_spec_limits():
    revolute = {j.get("name"): j for j in ROOT.iter("joint") if j.get("type") == "revolute"}
    assert len(revolute) == SPEC.num_dof == 14
    yaw = revolute["spine_yaw"].find("limit")
    assert float(yaw.get("upper")) == pytest.approx(SPEC.spine_joints[0].upper)
    assert float(yaw.get("effort")) == pytest.approx(SPEC.actuators["spine_servo"].stall_torque)


def test_knee_limits_follow_knee_direction():
    lim = {
        j.get("name"): j.find("limit") for j in ROOT.iter("joint") if j.find("limit") is not None
    }
    assert float(lim["front_left_knee"].get("upper")) < 0  # backward knee
    assert float(lim["rear_left_knee"].get("lower")) > 0  # forward knee


def test_is_a_single_tree_rooted_at_rear_segment():
    links = {link.get("name") for link in ROOT.iter("link")}
    children = [j.find("child").get("link") for j in ROOT.iter("joint")]
    assert len(children) == len(set(children)), "a link has two parents"
    roots = links - set(children)
    assert roots == {"rear_segment"}


def test_total_mass_matches_budget():
    total = sum(float(m.get("value")) for m in ROOT.iter("mass"))
    assert total == pytest.approx(SPEC.total_mass, abs=1e-6)


def test_inertias_are_physical():
    """Positive principal moments obeying the triangle inequality."""
    for link in ROOT.iter("link"):
        el = link.find("inertial/inertia")
        i = np.array([float(el.get(k)) for k in ("ixx", "iyy", "izz")])
        assert (i > 0).all(), link.get("name")
        assert i[0] + i[1] >= i[2] and i[0] + i[2] >= i[1] and i[1] + i[2] >= i[0]


def test_every_leg_has_a_foot_collision_sphere():
    for name in SPEC.legs.names:
        shank = next(lk for lk in ROOT.iter("link") if lk.get("name") == f"{name}_shank")
        assert shank.find("collision/geometry/sphere") is not None


def test_check_mode_detects_stale_file(tmp_path):
    stale = tmp_path / "cat01.urdf"
    stale.write_text("old", encoding="utf-8")
    assert urdf.main(["--out", str(stale), "--check"]) == 1
    assert urdf.main(["--out", str(stale)]) == 0
    assert urdf.main(["--out", str(stale), "--check"]) == 0


def test_urdf_matches_hand_written_kinematics():
    """Independent check: a third-party URDF parser must put the feet exactly
    where cat01.kinematics says they are, for random spine and leg angles."""
    yourdfpy = pytest.importorskip("yourdfpy")
    from cat01.kinematics import body

    robot = yourdfpy.URDF.load(str(urdf.DEFAULT_URDF), load_meshes=False)
    rng = np.random.default_rng(1)
    for _ in range(25):
        q = body.nominal_stance(SPEC) + rng.uniform(-0.3, 0.3, (4, 3))
        spine = rng.uniform(-0.4, 0.4, 2)
        cfg = {"spine_yaw": spine[0], "spine_pitch": spine[1]}
        for name, q_leg in zip(SPEC.legs.names, q, strict=True):
            for joint, value in zip(("hip_abad", "hip_flex", "knee"), q_leg, strict=True):
                cfg[f"{name}_{joint}"] = value
        robot.update_cfg(cfg)
        expected = body.foot_positions(SPEC, q, spine)
        for i, name in enumerate(SPEC.legs.names):
            T = robot.get_transform(f"{name}_shank", "rear_segment")
            foot = (T @ np.array([0, 0, -SPEC.legs.shank_length, 1]))[:3]
            assert foot == pytest.approx(expected[i], abs=1e-9)
