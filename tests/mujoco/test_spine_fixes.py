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


def test_default_trial_spec_keeps_the_legacy_behaviour():
    t = TrialSpec("rigid", "stand", "left", 1.0, 0.1, 0)
    assert t.mass_normalised is False and t.push_at_trunk is False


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
