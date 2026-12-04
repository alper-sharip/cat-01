"""MuJoCo backend tests (CPU, fast; run in CI). Skipped if mujoco is missing."""

import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from cat01.config import REPO_ROOT, load_yaml  # noqa: E402
from cat01.control.controller import ScriptedController  # noqa: E402
from cat01.description import joints  # noqa: E402
from cat01.kinematics import body  # noqa: E402
from cat01.locomotion.gait import Command  # noqa: E402
from cat01.mujoco_sim.env import Cat01MujocoEnv  # noqa: E402

LOC = load_yaml(REPO_ROOT / "configs" / "locomotion.yaml")


@pytest.fixture(scope="module")
def env():
    return Cat01MujocoEnv("active")


def test_mass_and_joints_match_spec(env):
    assert env.model.body_mass.sum() == pytest.approx(env.spec.total_mass, abs=1e-9)
    assert env.active_mask.sum() == 14
    assert Cat01MujocoEnv("rigid").active_mask.sum() == 12


def test_free_fall_matches_the_integrator_exactly(env):
    """With no torques, the CoM follows semi-implicit Euler's discrete free fall."""
    env.reset(height=0.5)
    z0, dt = env.com()[2], env.dt
    for n in range(1, 100):
        env.data.ctrl[:] = 0.0
        mujoco.mj_step(env.model, env.data)
        mujoco.mj_forward(env.model, env.data)
        assert env.com()[2] == pytest.approx(z0 - 9.81 * dt * dt * n * (n + 1) / 2, abs=1e-9)


def test_python_clearance_check_agrees_with_mujoco_exact_distance(env):
    b = env.geoms["boxes"]
    yaw_j, pitch_j = env.spec.spine_joints
    for yaw in np.linspace(yaw_j.lower, yaw_j.upper, 5):
        for pitch in np.linspace(pitch_j.lower, pitch_j.upper, 5):
            env.reset(height=0.5)
            env.data.qpos[env._qadr[0]] = yaw
            env.data.qpos[env._qadr[1]] = pitch
            mujoco.mj_forward(env.model, env.data)
            exact = mujoco.mj_geomDistance(
                env.model, env.data, int(b[0]), int(b[1]), 0.1, np.zeros(6)
            )
            assert exact > 0.0015, (yaw, pitch)  # real clearance at every limit combination
            assert body.segment_clearance(env.spec, yaw, pitch) == pytest.approx(exact, abs=5e-4)


@pytest.mark.parametrize("condition", ["rigid", "locked", "active"])
def test_stands_still(condition):
    e = Cat01MujocoEnv(condition)
    s = e.reset()
    target = e.default_pose()
    for _ in range(int(4 / e.control_dt)):
        s = e.step(target)
    assert abs(s.base_pos[2] - joints.standing_root_height(e.spec)) < 0.015
    assert math.degrees(s.tilt) < 5
    assert s.foot_contact.all()


def test_trot_tracks_commanded_speed():
    e = Cat01MujocoEnv("locked")
    ctl = ScriptedController(e.spec, "locked", LOC)
    s = e.reset()
    for _ in range(50):
        s = e.step(ctl.compute(s, Command(), e.control_dt))
    x0, t0 = e.com()[0], s.t
    for _ in range(int(4 / e.control_dt)):
        s = e.step(ctl.compute(s, Command(vx=0.15), e.control_dt))
        assert not e.fallen(s)
    assert (e.com()[0] - x0) / (s.t - t0) == pytest.approx(0.15, rel=0.15)
