"""Load and validate the CAT-01 robot specification (configs/robot.yaml).

Why this module exists
----------------------
Every downstream piece — the USD model, the mass/torque budget, Isaac Lab
actuator configs, experiment ablations — needs the same numbers. If each one
parsed YAML on its own, a typo would surface as a confusing physics bug weeks
later. Instead we parse once, into typed dataclasses, and fail loudly with a
list of every problem found.

This module is pure Python (PyYAML only) so it runs on the development Mac.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROBOT_CONFIG = REPO_ROOT / "configs" / "robot.yaml"

BODY_LINKS = ("front_segment", "rear_segment", "head", "spine_cross")
KNEE_DIRECTIONS = ("forward", "backward")
LEG_LINKS = ("hip", "thigh", "shank")
VALID_AXES = ("x", "y", "z")


class ConfigError(ValueError):
    """Raised when a config file is malformed. Lists every problem at once."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("Invalid robot config:\n  - " + "\n  - ".join(problems))


@dataclass(frozen=True)
class Box:
    length: float
    width: float
    height: float


@dataclass(frozen=True)
class Actuator:
    name: str
    stall_torque: float  # N·m, peak torque at zero speed
    continuous_torque: float  # N·m, what it can hold without overheating
    max_velocity: float  # rad/s, no-load speed
    mass: float  # kg


@dataclass(frozen=True)
class Joint:
    name: str
    axis: str
    lower: float
    upper: float
    actuator: str

    @property
    def range(self) -> float:
        return self.upper - self.lower


@dataclass(frozen=True)
class Component:
    name: str
    link: str
    mass: float
    count: int = 1
    per_leg: bool = False

    @property
    def total_mass(self) -> float:
        """Mass this entry contributes to the whole robot."""
        return self.mass * self.count * (4 if self.per_leg else 1)


@dataclass(frozen=True)
class Legs:
    names: tuple[str, ...]
    hip_spacing_x: float
    hip_spacing_y: float
    hip_offset_y: float
    knee_direction: dict[str, str]  # {"front": ..., "rear": ...}
    thigh_length: float
    shank_length: float
    foot_radius: float
    nominal_stance_height: float
    joints: tuple[Joint, ...]


@dataclass(frozen=True)
class RobotSpec:
    name: str
    spec_version: str
    gravity: float
    front_segment: Box
    rear_segment: Box
    head: Box
    spine_gap: float
    spine_joints: tuple[Joint, ...]
    legs: Legs
    actuators: dict[str, Actuator]
    components: tuple[Component, ...] = field(default_factory=tuple)

    # ---- derived quantities -------------------------------------------------
    @property
    def num_leg_dof(self) -> int:
        return len(self.legs.names) * len(self.legs.joints)

    @property
    def num_spine_dof(self) -> int:
        return len(self.spine_joints)

    @property
    def num_dof(self) -> int:
        return self.num_leg_dof + self.num_spine_dof

    def link_mass(self, link: str) -> float:
        """Mass of ONE instance of a link (e.g. one thigh), from the budget."""
        return sum(c.mass * c.count for c in self.components if c.link == link)

    @property
    def total_mass(self) -> float:
        return sum(c.total_mass for c in self.components)

    @property
    def leg_mass(self) -> float:
        """Mass of one complete leg (hip + thigh + shank links)."""
        return sum(self.link_mass(link) for link in LEG_LINKS)


# ---- parsing ---------------------------------------------------------------


def _box(raw: Any, where: str, problems: list[str]) -> Box:
    try:
        box = Box(float(raw["length"]), float(raw["width"]), float(raw["height"]))
    except (KeyError, TypeError, ValueError) as exc:
        problems.append(f"{where}: needs numeric length/width/height ({exc})")
        return Box(0.0, 0.0, 0.0)
    if min(box.length, box.width, box.height) <= 0:
        problems.append(f"{where}: dimensions must be positive, got {box}")
    return box


def _joint(raw: dict, where: str, actuators: dict, problems: list[str]) -> Joint:
    j = Joint(
        name=str(raw.get("name", "?")),
        axis=str(raw.get("axis", "?")),
        lower=float(raw.get("lower", 0.0)),
        upper=float(raw.get("upper", 0.0)),
        actuator=str(raw.get("actuator", "?")),
    )
    if j.axis not in VALID_AXES:
        problems.append(f"{where}.{j.name}: axis must be one of {VALID_AXES}, got {j.axis!r}")
    if j.lower >= j.upper:
        problems.append(f"{where}.{j.name}: lower limit {j.lower} must be < upper {j.upper}")
    if j.actuator not in actuators:
        problems.append(f"{where}.{j.name}: unknown actuator {j.actuator!r}")
    return j


def parse_robot_spec(data: dict) -> RobotSpec:
    """Turn a raw YAML dict into a validated RobotSpec (raises ConfigError)."""
    problems: list[str] = []

    actuators: dict[str, Actuator] = {}
    for name, a in (data.get("actuators") or {}).items():
        try:
            act = Actuator(
                name,
                float(a["stall_torque"]),
                float(a["continuous_torque"]),
                float(a["max_velocity"]),
                float(a["mass"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            problems.append(f"actuators.{name}: missing/invalid field ({exc})")
            continue
        if act.continuous_torque > act.stall_torque:
            problems.append(f"actuators.{name}: continuous torque exceeds stall torque")
        if min(act.stall_torque, act.continuous_torque, act.max_velocity, act.mass) <= 0:
            problems.append(f"actuators.{name}: all values must be positive")
        actuators[name] = act

    body = data.get("body") or {}
    front = _box(body.get("front_segment"), "body.front_segment", problems)
    rear = _box(body.get("rear_segment"), "body.rear_segment", problems)
    head = _box(body.get("head"), "body.head", problems)
    spine_gap = float(body.get("spine_gap", 0.0))
    if spine_gap < 0:
        problems.append("body.spine_gap must be >= 0")

    spine_joints = tuple(
        _joint(j, "spine", actuators, problems) for j in (data.get("spine") or {}).get("joints", [])
    )

    raw_legs = data.get("legs") or {}
    leg_joints = tuple(_joint(j, "legs", actuators, problems) for j in raw_legs.get("joints", []))
    try:
        legs = Legs(
            names=tuple(raw_legs["names"]),
            hip_spacing_x=float(raw_legs["hip_spacing_x"]),
            hip_spacing_y=float(raw_legs["hip_spacing_y"]),
            hip_offset_y=float(raw_legs["hip_offset_y"]),
            knee_direction=dict(raw_legs["knee_direction"]),
            thigh_length=float(raw_legs["thigh_length"]),
            shank_length=float(raw_legs["shank_length"]),
            foot_radius=float(raw_legs["foot_radius"]),
            nominal_stance_height=float(raw_legs["nominal_stance_height"]),
            joints=leg_joints,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(problems + [f"legs: missing/invalid field ({exc})"]) from exc

    for end in ("front", "rear"):
        if legs.knee_direction.get(end) not in KNEE_DIRECTIONS:
            problems.append(f"legs.knee_direction.{end} must be one of {KNEE_DIRECTIONS}")
    if len(legs.names) != 4:
        problems.append(f"legs.names: expected 4 legs, got {len(legs.names)}")
    reach = legs.thigh_length + legs.shank_length
    if not 0 < legs.nominal_stance_height < reach:
        problems.append(
            f"legs.nominal_stance_height {legs.nominal_stance_height} must be between 0 and "
            f"thigh+shank ({reach:.3f}); a fully straight leg is a kinematic singularity"
        )

    all_names = [j.name for j in spine_joints + leg_joints]
    dupes = {n for n in all_names if all_names.count(n) > 1}
    if dupes:
        problems.append(f"duplicate joint names: {sorted(dupes)}")

    components = []
    for c in data.get("mass_budget") or []:
        comp = Component(
            str(c.get("name", "?")).strip(),
            str(c.get("link", "?")),
            float(c.get("mass", 0.0)),
            int(c.get("count", 1)),
            bool(c.get("per_leg", False)),
        )
        valid_links = LEG_LINKS if comp.per_leg else BODY_LINKS
        if comp.link not in valid_links:
            problems.append(
                f"mass_budget '{comp.name}': link {comp.link!r} not in {valid_links} "
                f"(per_leg={comp.per_leg})"
            )
        if comp.mass <= 0 or comp.count < 1:
            problems.append(f"mass_budget '{comp.name}': mass and count must be positive")
        components.append(comp)
    for link in BODY_LINKS + LEG_LINKS:
        if not any(c.link == link for c in components):
            problems.append(f"mass_budget: no components assigned to link {link!r}")

    if problems:
        raise ConfigError(problems)

    return RobotSpec(
        name=str(data.get("name", "CAT-01")),
        spec_version=str(data.get("spec_version", "0.0.0")),
        gravity=float(data.get("gravity", 9.81)),
        front_segment=front,
        rear_segment=rear,
        head=head,
        spine_gap=spine_gap,
        spine_joints=spine_joints,
        legs=legs,
        actuators=actuators,
        components=tuple(components),
    )


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ConfigError([f"{path}: top level must be a mapping"])
    return data


def load_robot_spec(path: str | Path = DEFAULT_ROBOT_CONFIG) -> RobotSpec:
    """Load configs/robot.yaml (or another file) as a validated RobotSpec."""
    return parse_robot_spec(load_yaml(path))
