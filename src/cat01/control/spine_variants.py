"""One namespace for every spine hardware variant used in the experiments.

Variants are defined in two pre-registered configs:

* ``experiments/spine_actuators/config.yaml`` — the actuator sweep (``variants`` and the
  post-hoc ``ablation_variants``);
* ``experiments/spine_fixes/config.yaml`` — the spine-fixes experiment (``variants``);
* ``experiments/spine_motors/config.yaml`` — the real-motor comparison (``motors`` and
  ``references``; each entry's ``variant`` plus its ``label``).

Reflex variants take their trigger signal and threshold from
``experiments/spine_fixes/reflex_calibration.yaml``, which is *written by*
``scripts/calibrate_reflex.py`` from tuning seeds only. Until that file exists a reflex
variant resolves with ``signal``/``threshold`` set to ``None`` and cannot be built.
A reflex actuator with ``trigger: amended`` reads ``reflex_calibration_amended.yaml``
(``calibrate_reflex.py --amended``) instead; one that states its own ``signal`` and
``threshold`` (the oracle diagnostic) is left alone.
"""

from __future__ import annotations

import copy
from pathlib import Path

from cat01.config import REPO_ROOT, load_yaml

SWEEP_CONFIG = REPO_ROOT / "experiments" / "spine_actuators" / "config.yaml"
FIXES_CONFIG = REPO_ROOT / "experiments" / "spine_fixes" / "config.yaml"
MOTORS_CONFIG = REPO_ROOT / "experiments" / "spine_motors" / "config.yaml"
REFLEX_CALIBRATION = REPO_ROOT / "experiments" / "spine_fixes" / "reflex_calibration.yaml"
# second calibration with two extra candidate signals (amendment made before evaluation)
REFLEX_CALIBRATION_AMENDED = (
    REPO_ROOT / "experiments" / "spine_fixes" / "reflex_calibration_amended.yaml"
)


def load_reflex_calibration(path: Path = REFLEX_CALIBRATION) -> dict | None:
    """``{signal, threshold, ...}`` from the calibration script, or None if not run yet."""
    return load_yaml(path) if path.exists() else None


def resolve_variant(variant: dict, calibration: dict | None, amended: dict | None = None) -> dict:
    """Copy of ``variant`` with a reflex actuator's signal/threshold filled from calibration."""
    v = copy.deepcopy(variant)
    act = v.get("actuator", {})
    if act.get("type") == "reflex":
        source = amended if act.get("trigger") == "amended" else calibration
        for key in ("signal", "threshold"):
            if act.get(key) is None:
                act[key] = source[key] if source else None
    return v


def load_spine_variants(
    sweep_config: Path = SWEEP_CONFIG,
    fixes_config: Path = FIXES_CONFIG,
    calibration_path: Path = REFLEX_CALIBRATION,
    amended_path: Path = REFLEX_CALIBRATION_AMENDED,
) -> dict[str, dict]:
    """Every named variant from both configs. Names must be unique across them."""
    sweep = load_yaml(sweep_config)
    out = {**sweep["variants"], **sweep.get("ablation_variants", {})}
    if fixes_config.exists():
        calibration = load_reflex_calibration(calibration_path)
        amended = load_reflex_calibration(amended_path)
        for name, v in load_yaml(fixes_config)["variants"].items():
            if name in out:
                raise ValueError(f"spine variant {name!r} is defined in both configs")
            out[name] = resolve_variant(v, calibration, amended)
    if MOTORS_CONFIG.exists():
        motors = load_yaml(MOTORS_CONFIG)
        for name, m in {**motors["motors"], **motors["references"]}.items():
            if name == "rigid":
                continue  # the same rigid body as in the sweep config
            if name in out:
                raise ValueError(f"spine variant {name!r} is defined in two configs")
            out[name] = {"label": m["label"], **copy.deepcopy(m["variant"])}
    return out
