import numpy as np
import pytest

from cat01.config import REPO_ROOT, load_yaml
from cat01.control import actuator
from cat01.control.spine_actuators import (
    PassiveSpring,
    PDServo,
    ReflexServo,
    SeriesElastic,
    make_actuator,
)

CFG = load_yaml(REPO_ROOT / "experiments" / "spine_actuators" / "config.yaml")


def test_servo_without_backlash_matches_the_shared_dc_motor_law():
    s = PDServo(kp=8, kd=0.2, stall=1.5, vmax=6.0)
    for q, qd, tgt in [(0.0, 0.0, 0.1), (0.05, -1.0, 0.0), (0.3, 4.0, -0.3)]:
        assert s.torque(q, qd, tgt, 0.002) == pytest.approx(
            float(actuator.dc_motor_torque(q, qd, tgt, 8, 0.2, 1.5, 6.0))
        )


def test_backlash_gives_no_torque_inside_the_play_and_offsets_outside():
    s = PDServo(kp=10, kd=0.0, stall=5, vmax=100, backlash_rad=np.radians(1.0))
    assert s.torque(0.0, 0.0, np.radians(0.4), 0.002) == 0.0
    assert s.torque(0.0, 0.0, np.radians(1.5), 0.002) == pytest.approx(10 * np.radians(1.0))


def test_passive_spring_ignores_target():
    p = PassiveSpring(k=8, d=0.2)
    assert p.torque(0.1, 0.0, 99.0, 0.002) == pytest.approx(-0.8)


def test_sea_settles_to_spring_holding_static_load():
    """Joint held at q=0.02 against target 0: the motor settles, and the spring
    then transmits exactly k * deflection."""
    sea = make_actuator(CFG["variants"]["sea"]["actuator"])
    sea.reset()
    for _ in range(5000):
        tau = sea.torque(0.02, 0.0, 0.0, 0.002)
    assert sea.omega == pytest.approx(0.0, abs=1e-6)
    assert tau == pytest.approx(sea.spring_k * sea.last_deflection, rel=1e-6)
    # series stiffness: motor kp and spring k in series
    k_series = 1 / (1 / sea.spring_k + 1 / sea.motor_kp)
    assert -tau / 0.02 == pytest.approx(k_series, rel=1e-3)


def test_sea_motor_winds_the_spring_until_it_stalls():
    """Joint clamped at 0, target 0.2 rad: the motor winds the spring until the
    spring torque equals stall torque, at theta = stall / k (0.075 rad)."""
    sea = SeriesElastic(20, 0.05, 40, 0.45, 0.005, 1.5, 6.0)
    sea.reset()
    for _ in range(2000):
        tau = sea.torque(0.0, 0.0, 0.2, 0.002)
    assert np.isfinite(sea.omega)
    assert sea.theta == pytest.approx(1.5 / 20, abs=1e-6)
    assert tau == pytest.approx(1.5, abs=1e-6)


def test_every_variant_builds_and_is_explicit_pd_stable():
    from cat01.config import load_robot_spec

    spine_inertia = actuator.link_inertia_about_joints(load_robot_spec())["spine"]
    for name, v in CFG["variants"].items():
        if "actuator" not in v:
            continue
        a = v["actuator"]
        make_actuator(a)
        if a["type"] in ("servo", "qdd"):
            rho = actuator.spectral_radius(a["kp"], a["kd"], spine_inertia + v["armature"], 0.002)
            assert rho < 1.0, name


# ---------------------------------------------------------------- ReflexServo
DT = 0.002


def _reflex(**kw):
    args = dict(
        soft_kp=8,
        soft_kd=0.2,
        stiff_kp=320,
        stiff_kd=1.2728,
        stall=1.5,
        vmax=6.0,
        signal="gyro_rp",
        threshold=2.0,
        delay=0.01,
        hold=0.5,
    )
    return ReflexServo(**{**args, **kw})


def _run_reflex(r, signal_at_step, steps):
    """Feed one signal value per physics step; return the steps on which it was stiff."""
    stiff = []
    for k in range(steps):
        r.sense({"gyro_rp": signal_at_step.get(k, 0.0), "other": 99.0})
        if r.stiff:
            stiff.append(k)
        r.torque(0.001, 0.0, 0.0, DT)
    return stiff


def test_reflex_is_the_soft_servo_until_triggered_and_the_stiff_one_after():
    r = _reflex()
    q, qd = 0.002, 0.1  # small enough that neither gain set reaches the torque limit
    soft = float(actuator.dc_motor_torque(q, qd, 0.0, 8, 0.2, 1.5, 6.0))
    stiff = float(actuator.dc_motor_torque(q, qd, 0.0, 320, 1.2728, 1.5, 6.0))
    assert soft != pytest.approx(stiff)
    r.sense({"gyro_rp": 1.9})
    assert r.torque(q, qd, 0.0, DT) == pytest.approx(soft)
    r.sense({"gyro_rp": 2.1})  # trigger; stiff gains arrive after the 10 ms delay
    for _ in range(5):
        assert r.torque(q, qd, 0.0, DT) == pytest.approx(soft)
        r.sense({"gyro_rp": 0.0})
    assert r.torque(q, qd, 0.0, DT) == pytest.approx(stiff)
    assert r.triggers == 1


def test_reflex_delay_and_hold_are_exact_in_physics_steps():
    r = _reflex()
    stiff = _run_reflex(r, {10: 5.0}, 400)
    # trigger on step 10 -> stiff 5 steps (0.01 s) later, for 250 steps (0.5 s)
    assert stiff == list(range(15, 265))
    assert r.triggers == 1 and r.retrigger_samples == 0
    assert r.stiff_time == pytest.approx(0.5)
    assert r.idle


def test_reflex_signal_at_the_threshold_does_not_trigger():
    r = _reflex()
    assert _run_reflex(r, {3: 2.0}, 50) == []  # strictly greater than the threshold
    assert r.triggers == 0


def test_reflex_retrigger_extends_the_hold_without_counting_a_new_trigger():
    r = _reflex()
    stiff = _run_reflex(r, {10: 5.0, 100: 5.0, 101: 5.0}, 500)
    # release moves to (last above-threshold step 101) + delay 5 + hold 250
    assert stiff == list(range(15, 356))
    assert r.triggers == 1 and r.retrigger_samples == 2


def test_reflex_counts_a_second_trigger_after_release_and_reset_clears_everything():
    r = _reflex()
    stiff = _run_reflex(r, {10: 5.0, 300: 5.0}, 600)
    assert stiff == list(range(15, 265)) + list(range(305, 555))
    assert r.triggers == 2
    r.reset()
    assert (r.triggers, r.retrigger_samples, r.stiff_time, r.t) == (0, 0, 0.0, 0.0)
    assert r.idle and not r.stiff and r.last_trigger_t is None


def test_reflex_torque_never_exceeds_the_motor_limit_when_it_switches():
    r = _reflex()
    r.sense({"gyro_rp": 9.0})
    taus = [r.torque(0.2, 0.0, 0.0, DT) for _ in range(20)]  # 0.2 rad error
    assert max(abs(t) for t in taus) <= 1.5 + 1e-12
    assert taus[0] == pytest.approx(-1.5)  # soft: 8 * 0.2 = 1.6 already clips at stall


def test_make_actuator_builds_a_reflex_and_refuses_an_uncalibrated_one():
    spec = dict(
        type="reflex",
        soft=dict(kp=8, kd=0.2),
        stiff=dict(kp=320, kd=1.2728),
        stall=1.5,
        vmax=6.0,
        delay=0.01,
        hold=0.5,
    )
    with pytest.raises(ValueError, match="calibrate_reflex"):
        make_actuator({**spec, "signal": None, "threshold": None})
    r = make_actuator({**spec, "signal": "spine_speed", "threshold": 3.0})
    assert isinstance(r, ReflexServo)
    assert (r.soft_kp, r.stiff_kp, r.signal, r.threshold) == (8, 320, "spine_speed", 3.0)
