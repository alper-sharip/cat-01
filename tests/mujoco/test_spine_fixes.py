"""Spine-fixes mechanics in MuJoCo: mass-normalised pushes, body signals, reflex in the loop."""

import math
from dataclasses import replace

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from cat01.config import REPO_ROOT, load_yaml  # noqa: E402
from cat01.control.controller import ScriptedController  # noqa: E402
from cat01.control.spine_variants import load_spine_variants  # noqa: E402
from cat01.locomotion.gait import Command  # noqa: E402
from cat01.mujoco_sim.env import SIGNALS, Cat01MujocoEnv  # noqa: E402
from cat01.mujoco_sim.push import TrialSpec, push_force_scale, run_trial  # noqa: E402

VARIANTS = load_spine_variants()
LOC = load_yaml(REPO_ROOT / "configs" / "locomotion.yaml")


def _masses(name: str) -> tuple[float, float]:
    """(mass of the unmodified model, mass after the variant) as run_trial reads them."""
    env = Cat01MujocoEnv("locked")
    m_ref = float(env.model.body_subtreemass[env._root])
    env.use_spine_variant(VARIANTS[name])
    return m_ref, float(env.model.body_subtreemass[env._root])


def test_push_scale_is_exactly_one_without_added_mass():
    for name in ("servo_locked", "servo_stiff", "xm430_no_mass", "servo_k320", "near_weld"):
        m_ref, m_total = _masses(name)
        assert push_force_scale(m_total, m_ref, True) == 1.0  # exact, not approx
    assert push_force_scale(1.5, 1.383, False) == 1.0  # flag off: never scaled


def test_push_scale_is_the_mass_ratio_with_added_motor_mass():
    for name in ("xm430", "xm430_active", "servo_plus_mass"):
        m_ref, m_total = _masses(name)
        extra = 2 * VARIANTS[name]["extra_mass_per_motor"]
        assert m_ref == pytest.approx(1.383)
        assert m_total == pytest.approx(m_ref + extra)
        assert push_force_scale(m_total, m_ref, True) == pytest.approx((1.383 + extra) / 1.383)


def test_mass_normalised_flag_changes_nothing_without_added_mass_and_scales_with_it():
    base = TrialSpec("locked", "stand", "left", 2.4, 0.1, 3, raibert_gain=0.15, observe=1.0)
    for name in ("servo_locked", "servo_k320"):
        off = run_trial(replace(base, spine_variant=name))
        on = run_trial(replace(base, spine_variant=name, mass_normalised=True))
        assert on == off  # every field, bit for bit
        assert on.push_scale == 1.0
    off = run_trial(replace(base, spine_variant="xm430"))
    on = run_trial(replace(base, spine_variant="xm430", mass_normalised=True))
    assert off.push_scale == 1.0
    assert on.push_scale == pytest.approx(1.433 / 1.383)
    assert on.max_displacement > off.max_displacement  # same robot, 3.6 % harder push


def test_default_trial_spec():
    t = TrialSpec("rigid", "stand", "left", 1.0, 0.1, 0)
    assert t.mass_normalised is False and t.legacy_rigid_push is False


def test_rigid_push_lands_on_the_trunk_by_default():
    """Regression for the rigid push bug: the whole force goes to the trunk body."""
    from cat01.mujoco_sim.push import push_split

    force = np.array([10.0, 0.0, 0.0])
    env = Cat01MujocoEnv("rigid")
    assert env._front < 0  # single trunk body
    split = push_split(env, force)
    assert list(split) == [env._root]
    np.testing.assert_array_equal(split[env._root], force)

    legacy = push_split(env, force, legacy_rigid_push=True)  # the old behaviour, on request
    last = env.model.nbody - 1
    assert set(legacy) == {last, env._root} and last != env._root
    assert 0.01 < legacy[last][0] / force[0] < 0.03  # ~1.8 % on a rear shank
    np.testing.assert_allclose(sum(legacy.values()), force)


def test_spined_push_is_shared_by_mass_and_ignores_the_legacy_switch():
    from cat01.mujoco_sim.push import push_split

    force = np.array([0.0, 10.0, 0.0])
    env = Cat01MujocoEnv("locked")
    a, b = push_split(env, force), push_split(env, force, legacy_rigid_push=True)
    assert set(a) == {env._front, env._root} == set(b)
    for body in a:
        np.testing.assert_array_equal(a[body], b[body])
    np.testing.assert_allclose(sum(a.values()), force)
    share = env.model.body_subtreemass[env._front] / env.model.body_subtreemass[env._root]
    np.testing.assert_allclose(a[env._front], force * share)


def test_env_push_refuses_a_missing_body():
    env = Cat01MujocoEnv("rigid")
    with pytest.raises(ValueError):
        env.push(np.array([1.0, 0.0, 0.0]), body="front_segment")


def test_body_signals_are_zero_at_rest_and_see_a_push():
    env = Cat01MujocoEnv("locked")
    env.signal_log = []
    env.reset()
    pose = env.default_pose()
    for _ in range(100):
        env.step(pose)
    calm = np.array(env.signal_log)[-250:, 1:]
    assert calm.shape[1] == len(SIGNALS)
    assert calm.max() < 0.05  # standing still: nothing moves
    env.signal_log = []
    env.push(np.array([0.0, 20.0, 0.0]))  # sideways, on the rear segment
    for _ in range(3):
        env.step(pose)
    hit = dict(zip(SIGNALS, np.array(env.signal_log)[:, 1:].max(axis=0), strict=True))
    assert hit["accel_h"] > 5.0  # 20 N on a 1.4 kg robot, less what the feet resist
    assert hit["gyro_rp"] > 0.1 and hit["spine_speed"] > 0.1
    # 6 ms into the push the longer windows still span it whole: same average acceleration
    assert hit["accel_h_50ms"] == pytest.approx(hit["accel_h"], rel=0.35)


def test_longer_acceleration_windows_average_the_same_velocity_history():
    env = Cat01MujocoEnv("locked")
    env.reset()
    env.signal_log = []
    pose = env.default_pose()
    env.push(np.array([6.0, 0.0, 0.0]))
    for _ in range(12):  # 120 physics steps = 0.24 s
        env.step(pose)
    log = np.array(env.signal_log)
    a10, a100 = log[:, 1 + SIGNALS.index("accel_h")], log[:, 1 + SIGNALS.index("accel_h_100ms")]
    assert a100[60:].max() <= a10[10:].max() + 1e-9  # averaging never exceeds the peak
    assert a100[-1] > 0.0 and np.isfinite(log).all()


def test_oracle_reflex_stiffens_10_ms_into_the_push_and_only_then():
    spec = TrialSpec(
        "locked", "stand", "left", 1.2, 0.1, 3, raibert_gain=0.15, observe=1.0,
        spine_variant="reflex_oracle_locked",
    )  # fmt: skip
    res = run_trial(spec)
    assert not res.fell
    assert res.spine_triggers_pre == 0 and not res.spine_stiff_at_push
    assert res.spine_triggers_post == 1
    assert res.spine_trigger_latency == pytest.approx(0.01)
    # stiff from push start + 0.01 s until push end + 0.5 s (+ the delay on the last sample)
    assert res.spine_stiff_time == pytest.approx(0.1 + 0.5, abs=0.005)
    soft = run_trial(replace(spec, spine_variant="servo_locked"))
    assert res.max_spine_deflection_deg < soft.max_spine_deflection_deg


def test_reflex_spine_trots_through_forced_switching_without_falling():
    v = load_spine_variants()["reflex_locked"]
    v = {**v, "actuator": {**v["actuator"], "signal": "gyro_rp", "threshold": 1e30}}
    env = Cat01MujocoEnv("locked")
    env.use_spine_variant(v)
    ctl = ScriptedController(env.spec, "locked", LOC)
    s, T = env.reset(), env.control_dt
    for k in range(int(4 / T)):
        if k % 50 == 0:  # once a second: 0.5 s stiff, 0.5 s soft
            for a in env.spine_actuators:
                a.sense({"gyro_rp": math.inf})
        s = env.step(ctl.compute(s, Command(vx=0.15 if k >= 50 else 0.0), T))
        assert not env.fallen(s) and np.isfinite(env.data.qpos).all()
    a = env.spine_actuators[0]
    assert a.triggers == 4
    assert a.stiff_time == pytest.approx(4 * 0.5)  # four complete 0.5 s holds
    assert math.degrees(env.spine_peak_q) < 5.0
