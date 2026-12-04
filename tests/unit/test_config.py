import copy

import pytest

from cat01.config import (
    DEFAULT_ROBOT_CONFIG,
    ConfigError,
    load_robot_spec,
    load_yaml,
    parse_robot_spec,
)


@pytest.fixture
def raw():
    return load_yaml(DEFAULT_ROBOT_CONFIG)


def test_default_spec_loads_with_14_dof():
    spec = load_robot_spec()
    assert spec.num_leg_dof == 12
    assert spec.num_spine_dof == 2
    assert spec.num_dof == 14


def test_link_masses_are_derived_from_budget():
    spec = load_robot_spec()
    # one thigh = knee motor + thigh frame entry
    assert spec.link_mass("thigh") == pytest.approx(0.077)
    per_leg = sum(spec.link_mass(link) for link in ("hip", "thigh", "shank"))
    assert spec.leg_mass == pytest.approx(per_leg)
    body = sum(
        spec.link_mass(link) for link in ("front_segment", "rear_segment", "head", "spine_cross")
    )
    assert spec.total_mass == pytest.approx(body + 4 * per_leg)


def test_dimensions_within_project_targets():
    """Prompt targets: length 25-30 cm, width 12-16 cm."""
    spec = load_robot_spec()
    length = (
        spec.front_segment.length + spec.spine_gap + spec.rear_segment.length + spec.head.length
    )
    assert 0.25 <= length <= 0.30
    width = spec.legs.hip_spacing_y + 2 * spec.legs.hip_offset_y
    assert 0.12 <= width <= 0.16


def test_inverted_joint_limit_is_rejected(raw):
    bad = copy.deepcopy(raw)
    bad["spine"]["joints"][0]["lower"] = 1.0
    with pytest.raises(ConfigError, match="lower limit"):
        parse_robot_spec(bad)


def test_unknown_actuator_is_rejected(raw):
    bad = copy.deepcopy(raw)
    bad["legs"]["joints"][2]["actuator"] = "does_not_exist"
    with pytest.raises(ConfigError, match="unknown actuator"):
        parse_robot_spec(bad)


def test_unreachable_stance_height_is_rejected(raw):
    bad = copy.deepcopy(raw)
    bad["legs"]["nominal_stance_height"] = 0.5
    with pytest.raises(ConfigError, match="nominal_stance_height"):
        parse_robot_spec(bad)


def test_mass_component_on_unknown_link_is_rejected(raw):
    bad = copy.deepcopy(raw)
    bad["mass_budget"].append({"name": "x", "link": "tail", "mass": 0.01})
    with pytest.raises(ConfigError, match="tail"):
        parse_robot_spec(bad)


def test_all_problems_reported_together(raw):
    bad = copy.deepcopy(raw)
    bad["spine"]["joints"][0]["lower"] = 1.0
    bad["legs"]["joints"][0]["axis"] = "w"
    with pytest.raises(ConfigError) as exc:
        parse_robot_spec(bad)
    assert len(exc.value.problems) >= 2
