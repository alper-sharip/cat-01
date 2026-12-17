"""The pre-registered spine-fixes config resolves, and its numbers follow its own rules."""

import math

import pytest

from cat01.config import REPO_ROOT, load_yaml
from cat01.control import actuator
from cat01.control.spine_actuators import ReflexServo, make_actuator
from cat01.control.spine_variants import (
    FIXES_CONFIG,
    SWEEP_CONFIG,
    load_reflex_calibration,
    load_spine_variants,
    resolve_variant,
)
from cat01.mujoco_sim.env import SIGNALS
from cat01.mujoco_sim.push import _variants

CFG = load_yaml(FIXES_CONFIG)
ALL = load_spine_variants()


def test_every_name_in_the_experiment_resolves_through_the_push_lookup():
    assert set(CFG["run_order"]) <= set(_variants())
    assert len(set(CFG["run_order"])) == len(CFG["run_order"]) == 17
    grouped = [n for names in CFG["groups"].values() for n in names]
    assert sorted(grouped) == sorted(CFG["run_order"])  # every variant in exactly one group
    for items in CFG["comparisons"].values():
        for c in items:
            assert c["a"] in CFG["run_order"] and c["b"] in CFG["run_order"], c


def test_new_names_do_not_shadow_the_actuator_sweep(tmp_path):
    sweep = load_yaml(SWEEP_CONFIG)
    old = set(sweep["variants"]) | set(sweep["ablation_variants"])
    assert not old & set(CFG["variants"])
    clash = tmp_path / "config.yaml"
    clash.write_text("variants:\n  servo_locked: {label: x, mode: locked}\n")
    with pytest.raises(ValueError, match="both configs"):
        load_spine_variants(fixes_config=clash)


def test_stiffness_ladder_follows_the_damping_rule_and_is_explicit_pd_stable():
    for name, kp in [
        ("servo_k80", 80),
        ("servo_k160", 160),
        ("servo_k320", 320),
        ("near_weld", 1000),
    ]:
        v = CFG["variants"][name]
        a = v["actuator"]
        assert a["kp"] == kp and v["mode"] == "locked"
        assert a["kd"] == pytest.approx(0.45 * math.sqrt(kp / 40), abs=1e-4)
        # worst case for explicit PD at dt = 2 ms: only the armature resists
        assert actuator.spectral_radius(a["kp"], a["kd"], v["armature"], 0.002) < 1.0, name
    for name in ("servo_k80", "servo_k160", "servo_k320", "servo_k320_active"):
        a = CFG["variants"][name]["actuator"]
        assert (a["stall"], a["vmax"]) == (1.5, 6.0)  # the bus-servo torque limit
    assert CFG["variants"]["servo_k320_active"]["mode"] == "active"
    for name in ("near_weld", "k320_strong", "rigid_trunk_push"):
        assert CFG["variants"][name]["diagnostic"] is True
        assert CFG["variants"][name]["label"].startswith("Diagnostic")


def test_reflex_soft_and_stiff_states_are_the_two_servos_it_is_compared_with():
    soft = load_yaml(SWEEP_CONFIG)["variants"]["servo_locked"]["actuator"]
    stiff = CFG["variants"]["servo_k320"]["actuator"]
    for name, mode in [("reflex_locked", "locked"), ("reflex_active", "active")]:
        v = CFG["variants"][name]
        a = v["actuator"]
        assert v["mode"] == mode and a["type"] == "reflex"
        assert a["soft"] == {"kp": soft["kp"], "kd": soft["kd"]}
        assert a["stiff"] == {"kp": stiff["kp"], "kd": stiff["kd"]}
        assert (a["stall"], a["vmax"]) == (soft["stall"], soft["vmax"])
        assert (a["delay"], a["hold"]) == (0.01, 0.5)
        # the trigger is never written by hand in the pre-registered config
        assert "signal" not in a and "threshold" not in a


def test_reflex_trigger_comes_from_the_calibration_file(tmp_path):
    raw = CFG["variants"]["reflex_locked"]
    uncalibrated = resolve_variant(raw, None)["actuator"]
    assert uncalibrated["signal"] is None and uncalibrated["threshold"] is None
    assert "signal" not in raw["actuator"]  # resolve_variant copies, it does not mutate
    cal = tmp_path / "reflex_calibration.yaml"
    cal.write_text("signal: accel_h\nthreshold: 12.5\n")
    got = load_spine_variants(calibration_path=cal)["reflex_active"]["actuator"]
    assert (got["signal"], got["threshold"]) == ("accel_h", 12.5)
    r = make_actuator(got)
    assert isinstance(r, ReflexServo) and r.threshold == 12.5
    missing = load_spine_variants(calibration_path=tmp_path / "nope.yaml")
    with pytest.raises(ValueError, match="calibrate_reflex"):
        make_actuator(missing["reflex_locked"]["actuator"])


def test_every_variant_of_the_experiment_builds_once_calibrated():
    cal = load_reflex_calibration()
    for name in CFG["run_order"]:
        v = ALL[name]
        assert v["mode"] in ("rigid", "locked", "active")
        if v["mode"] == "rigid":
            continue
        assert v["armature"] > 0
        if v["actuator"]["type"] == "reflex" and cal is None:
            with pytest.raises(ValueError):  # before scripts/calibrate_reflex.py has run
                make_actuator(v["actuator"])
            continue
        built = make_actuator(v["actuator"])
        if isinstance(built, ReflexServo):
            assert built.signal in SIGNALS and built.threshold == cal["threshold"] > 0


def test_calibration_rule_uses_tuning_seeds_only():
    cal = CFG["reflex_calibration"]
    assert min(cal["seeds"]) >= 1000 and min(cal["report_only"]["extended_seeds"]) >= 1000
    assert cal["signals"] == list(SIGNALS)
    assert cal["threshold_factor"] == 1.5
    grid = load_yaml(REPO_ROOT / CFG["reuse_push_grid_from"])
    assert max(range(grid["n_seeds"])) < 1000  # evaluation seeds never overlap
    assert CFG["mass_normalised"] is True
