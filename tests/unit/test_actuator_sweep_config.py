"""The actuator sweep config resolves and every variant builds an actuator."""

from cat01.config import REPO_ROOT, load_yaml
from cat01.control.spine_actuators import make_actuator
from cat01.mujoco_sim.push import _variants

CFG = REPO_ROOT / "experiments" / "spine_actuators" / "config.yaml"


def test_all_variants_resolve_and_build():
    cfg = load_yaml(CFG)
    names = {**cfg["variants"], **cfg["ablation_variants"]}
    assert set(names) <= set(_variants())
    for v in names.values():
        assert v["mode"] in ("rigid", "locked", "active")
        if v["mode"] != "rigid":
            assert make_actuator(v["actuator"]) is not None
            assert v["armature"] > 0


def test_ablations_change_one_thing_from_xm430():
    cfg = load_yaml(CFG)
    base, abl = cfg["variants"]["xm430"], cfg["ablation_variants"]
    assert "extra_mass_per_motor" not in abl["xm430_no_mass"]
    assert abl["xm430_low_inertia"]["armature"] != base["armature"]
    assert abl["xm430_kd045"]["actuator"]["kd"] != base["actuator"]["kd"]
