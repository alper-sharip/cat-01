"""The pre-registered spine-fixes config resolves, and its numbers follow its own rules."""

import math

import pytest

from cat01.config import REPO_ROOT, load_yaml
from cat01.control import actuator
from cat01.control.spine_actuators import ReflexServo, make_actuator
from cat01.control.spine_variants import (
    FIXES_CONFIG,
    REFLEX_CALIBRATION_AMENDED,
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
    assert len(set(CFG["run_order"])) == len(CFG["run_order"]) == 21  # 17 + 4 (amendment 1)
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


def test_amended_reflex_reads_the_second_calibration_and_the_oracle_reads_none(tmp_path):
    first, second = tmp_path / "a.yaml", tmp_path / "b.yaml"
    first.write_text("signal: accel_h\nthreshold: 21.0\n")
    second.write_text("signal: accel_h_100ms\nthreshold: 4.0\n")
    got = load_spine_variants(calibration_path=first, amended_path=second)
    assert got["reflex_locked"]["actuator"]["signal"] == "accel_h"
    for name in ("reflex2_locked", "reflex2_active"):
        a = got[name]["actuator"]
        assert (a["signal"], a["threshold"]) == ("accel_h_100ms", 4.0)
        assert a["soft"] == got["reflex_locked"]["actuator"]["soft"]
        assert a["stiff"] == got["reflex_locked"]["actuator"]["stiff"]
    for name in ("reflex_oracle_locked", "reflex_oracle_active"):
        v = got[name]
        assert v["oracle_trigger"] is True and v["diagnostic"] is True
        assert (v["actuator"]["signal"], v["actuator"]["threshold"]) == ("oracle", 0.5)
    only_first = load_spine_variants(calibration_path=first, amended_path=tmp_path / "no.yaml")
    assert only_first["reflex2_locked"]["actuator"]["threshold"] is None
    assert set(CFG["reflex_calibration_amendment"]["signals"]) == set(SIGNALS)
    assert CFG["reflex_calibration_amendment"]["reflex_variants"] == CFG["groups"]["fix3_amended"]


def test_every_variant_of_the_experiment_builds_once_calibrated():
    cals = {
        None: load_reflex_calibration(),
        "amended": load_reflex_calibration(REFLEX_CALIBRATION_AMENDED),
    }
    for name in CFG["run_order"]:
        v = ALL[name]
        assert v["mode"] in ("rigid", "locked", "active")
        if v["mode"] == "rigid":
            continue
        assert v["armature"] > 0
        a = v["actuator"]
        if a["type"] == "reflex" and a["signal"] is None:
            assert cals[a.get("trigger")] is None
            with pytest.raises(ValueError):  # before scripts/calibrate_reflex.py has run
                make_actuator(a)
            continue
        built = make_actuator(a)
        if isinstance(built, ReflexServo) and not v.get("oracle_trigger"):
            assert built.signal in SIGNALS
            assert built.threshold == cals[a.get("trigger")]["threshold"] > 0


def test_calibration_rule_uses_tuning_seeds_only():
    cal = CFG["reflex_calibration"]
    assert min(cal["seeds"]) >= 1000 and min(cal["report_only"]["extended_seeds"]) >= 1000
    assert cal["signals"] == ["spine_speed", "gyro_rp", "accel_h"]  # as pre-registered
    assert set(cal["signals"]) <= set(SIGNALS)
    assert cal["threshold_factor"] == 1.5
    grid = load_yaml(REPO_ROOT / CFG["reuse_push_grid_from"])
    assert max(range(grid["n_seeds"])) < 1000  # evaluation seeds never overlap
    assert CFG["mass_normalised"] is True
