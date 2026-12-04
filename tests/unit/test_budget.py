import math

import pytest

from cat01.config import load_robot_spec
from cat01.description import budget


def test_knee_lever_arm_matches_hand_calculation():
    # Equal links l, foot under hip at height h: cos(alpha) = h / (2l)
    link, h = 0.07, 0.11
    expected = link * math.sqrt(1 - (h / (2 * link)) ** 2)
    assert budget.knee_lever_arm(link, link, h) == pytest.approx(expected)


def test_straight_leg_has_zero_lever_arm():
    assert budget.knee_lever_arm(0.07, 0.07, 0.14) == pytest.approx(0.0, abs=1e-9)


def test_unreachable_height_raises():
    with pytest.raises(ValueError):
        budget.knee_lever_arm(0.07, 0.07, 0.2)


def test_fall_time_round_trip():
    for h in (0.3, 1.0, 2.0):
        assert budget.height_for_fall_time(budget.fall_time(h)) == pytest.approx(h)
    assert budget.fall_time(1.0) == pytest.approx(0.4515, abs=1e-3)


def test_torque_scales_with_load_case():
    rows = {r.case.name: r for r in budget.torque_table(load_robot_spec())}
    assert rows["trot"].knee_torque == pytest.approx(2 * rows["stand"].knee_torque)
    assert rows["stand"].knee_vs_stall < 1.0  # must at least be able to stand


def test_com_is_near_spine():
    """Design intent: battery in the rear balances head + compute in the front."""
    report = budget.mass_report(load_robot_spec())
    assert abs(report.com_x) < 0.01  # within 1 cm of the spine joint
    assert report.front_half + report.rear_half == pytest.approx(report.total)


def test_report_renders():
    text = budget.format_report(load_robot_spec())
    assert "14 (12 leg + 2 spine)" in text
    assert "NOT simulation results" in text
