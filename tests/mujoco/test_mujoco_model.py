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


def test_default_spine_is_stiff_and_legacy_restores_the_m7_gains():
    new, old = Cat01MujocoEnv("active"), Cat01MujocoEnv("active", legacy_spine_gains=True)
    assert list(new.kp[:2]) == [40.0, 40.0] and list(new.kd[:2]) == [0.45, 0.45]
    assert list(old.kp[:2]) == [8.0, 8.0] and list(old.kd[:2]) == [0.2, 0.2]
    assert (new.kp[2:] == 8.0).all() and (old.kp[2:] == 8.0).all()  # legs unchanged


def test_default_spine_equals_the_kp40_servo_variant():
    """The default env is the `servo_stiff_active` hardware from the experiments."""
    from cat01.config import REPO_ROOT, load_yaml
    from cat01.control.controller import ScriptedController
    from cat01.control.spine_variants import load_spine_variants
    from cat01.locomotion.gait import Command

    loc = load_yaml(REPO_ROOT / "configs" / "locomotion.yaml")
    a, b = Cat01MujocoEnv("active"), Cat01MujocoEnv("active", legacy_spine_gains=True)
    b.use_spine_variant(load_spine_variants()["servo_stiff_active"])
    out = []
    for env in (a, b):
        ctl = ScriptedController(env.spec, "active", loc)
        s = env.reset()
        for _ in range(100):
            s = env.step(ctl.compute(s, Command(vx=0.2), env.control_dt))
        out.append(env.data.qpos.copy())
    np.testing.assert_allclose(out[0], out[1], atol=1e-9)
