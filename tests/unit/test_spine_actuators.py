import numpy as np
import pytest

from cat01.config import REPO_ROOT, load_yaml
from cat01.control import actuator
from cat01.control.spine_actuators import PassiveSpring, PDServo, SeriesElastic, make_actuator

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
