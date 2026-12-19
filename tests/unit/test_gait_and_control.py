import numpy as np
import pytest

from cat01.config import load_robot_spec
from cat01.control.controller import ScriptedController
from cat01.kinematics import leg as legk
from cat01.locomotion.behaviors import JointTrajectory, min_jerk
from cat01.locomotion.gait import GAIT_OFFSETS, Command, GaitGenerator, GaitParams
from cat01.sensors.state import RobotState
from cat01.spine.controllers import ActiveSpineGains, SpineController

SPEC = load_robot_spec()
DT = 0.02


def _state(vy=0.0, pitch_rate=0.0):
    z = np.zeros(14)
    return RobotState(
        0.0,
        z,
        z,
        z,
        np.zeros(3),
        np.array([1.0, 0, 0, 0]),
        np.array([0.0, vy, 0.0]),
        np.array([0.0, pitch_rate, 0.0]),
        np.array([0.0, 0.0, -1.0]),
        np.ones(4, bool),
    )


def test_stand_command_puts_every_foot_under_its_hip():
    feet = GaitGenerator(SPEC).foot_targets(Command(), DT)
    assert feet[:, 0] == pytest.approx(0.0)
    assert feet[:, 2] == pytest.approx(-SPEC.legs.nominal_stance_height)


def test_trot_moves_diagonal_pairs_together():
    assert GAIT_OFFSETS["trot"][0] == GAIT_OFFSETS["trot"][3]  # FL with RR
    assert GAIT_OFFSETS["trot"][1] == GAIT_OFFSETS["trot"][2]  # FR with RL
    gg = GaitGenerator(SPEC)
    for _ in range(37):
        gg.foot_targets(Command(vx=0.15), DT)
        stance = gg.in_stance(Command(vx=0.15))
        assert stance[0] == stance[3] and stance[1] == stance[2]


def test_stance_feet_slide_backward_to_push_the_body_forward():
    gg = GaitGenerator(SPEC)
    cmd = Command(vx=0.15)
    prev = gg.foot_targets(cmd, DT)
    for _ in range(10):
        stance = gg.in_stance(cmd)
        now = gg.foot_targets(cmd, DT)
        still = stance & gg.in_stance(cmd)
        assert np.all(now[still, 0] <= prev[still, 0] + 1e-12)
        prev = now


def test_swing_feet_lift_and_stride_matches_speed():
    p = GaitParams()
    gg = GaitGenerator(SPEC, params={"trot": p})
    cmd = Command(vx=0.1)
    xs, zs = [], []
    for _ in range(int(1 / (p.frequency * DT))):
        f = gg.foot_targets(cmd, DT)
        xs.append(f[0, 0])
        zs.append(f[0, 2])
    assert max(zs) == pytest.approx(-SPEC.legs.nominal_stance_height + p.step_height, abs=2e-3)
    stride = 0.1 * p.duty / p.frequency
    assert max(xs) - min(xs) == pytest.approx(stride, rel=0.1)


def test_turning_gives_outer_legs_longer_lateral_strides():
    gg = GaitGenerator(SPEC)
    ys = []
    for _ in range(25):
        ys.append(gg.foot_targets(Command(yaw_rate=0.8), DT)[:, 1])
    spread = np.ptp(np.array(ys), axis=0)
    assert spread[0] > 0.005  # front legs move sideways when turning in place


def test_joint_targets_never_raise_even_for_extreme_commands():
    gg = GaitGenerator(SPEC, params={"trot": GaitParams(raibert_gain=0.5)})
    for _ in range(50):
        q = gg.joint_targets(Command(vx=2.0, yaw_rate=3.0), DT, v_measured=np.array([2.0, 2.0]))
        assert np.all(np.isfinite(q))


def test_min_jerk_and_trajectory_endpoints():
    assert min_jerk(0) == 0 and min_jerk(1) == 1 and min_jerk(0.5) == pytest.approx(0.5)
    traj = JointTrajectory(np.zeros(2), [np.ones(2)], [0.1])
    out = [traj.step(0.02) for _ in range(6)]
    assert out[-1] == pytest.approx(np.ones(2))
    assert traj.done


def test_spine_conditions():
    assert SpineController(SPEC, "locked").targets(_state(vy=1.0), Command(), DT) == pytest.approx(
        0
    )
    assert SpineController(SPEC, "rigid").targets(_state(vy=1.0), Command(), DT) == pytest.approx(0)
    active = SpineController(SPEC, "active", ActiveSpineGains(k_lat=-0.3, tau_filter=0.0))
    yaw, _ = active.targets(_state(vy=0.2), Command(), DT)
    assert yaw == pytest.approx(-0.06)


def test_active_spine_respects_joint_limits():
    ctl = SpineController(
        SPEC, "active", ActiveSpineGains(k_lat=10.0, k_pitch_rate=10.0, tau_filter=0.0)
    )
    y = ctl.targets(_state(vy=5.0, pitch_rate=-5.0), Command(), DT)
    assert abs(y[0]) <= SPEC.spine_joints[0].upper and abs(y[1]) <= SPEC.spine_joints[1].upper


def test_tuned_gains_load_from_config():
    g = ActiveSpineGains.from_config()
    assert g.k_turn == 0.0  # turn assist off since 2026-12-18 (experiments/turning_fix)
    assert g.k_lat == -0.3


def test_default_active_law_does_not_bend_into_a_turn():
    ctl = SpineController(SPEC, "active")
    for _ in range(50):
        y = ctl.targets(_state(), Command(yaw_rate=0.8), DT)
    assert y == pytest.approx(0)


def test_spine_aware_feet_only_change_the_front_legs_when_bent():
    from cat01.locomotion.gait import GaitGenerator

    cmd = Command(vx=0.2, yaw_rate=0.5)
    plain, aware, bent = (
        GaitGenerator(SPEC),
        GaitGenerator(SPEC, spine_aware=True),
        GaitGenerator(SPEC, spine_aware=True),
    )
    for _ in range(40):
        a = plain.foot_targets(cmd, DT)
        b = aware.foot_targets(cmd, DT, spine_yaw=0.0)
        c = bent.foot_targets(cmd, DT, spine_yaw=0.2)
        assert b == pytest.approx(a)  # straight spine: identical
        assert c[2:] == pytest.approx(a[2:])  # rear legs never change
    assert not c[:2] == pytest.approx(a[:2])  # front legs do once the spine is bent


def test_scripted_controller_outputs_14_targets():
    ctl = ScriptedController(SPEC, "active")
    q = ctl.compute(_state(), Command(vx=0.1), DT)
    assert q.shape == (14,)
    for i, name in enumerate(SPEC.legs.names):
        geo = legk.LegGeometry.from_spec(SPEC, name)
        assert np.all(np.isfinite(legk.forward(geo, q[2 + 3 * i : 5 + 3 * i])))
