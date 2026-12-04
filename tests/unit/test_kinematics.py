import numpy as np
import pytest

from cat01.config import load_robot_spec
from cat01.description import budget
from cat01.kinematics import body
from cat01.kinematics import leg as legk

SPEC = load_robot_spec()
LEGS = SPEC.legs.names


@pytest.fixture(params=LEGS)
def geo(request):
    return legk.LegGeometry.from_spec(SPEC, request.param)


def test_zero_pose_is_straight_down(geo):
    foot = legk.forward(geo, np.zeros(3))
    expected = [0.0, geo.side * geo.hip_offset, -(geo.thigh + geo.shank)]
    assert foot == pytest.approx(expected)


def test_positive_hip_flex_swings_foot_backward(geo):
    assert legk.forward(geo, np.array([0.0, 0.3, 0.0]))[0] < 0


def test_ik_round_trip_on_random_reachable_points(geo):
    rng = np.random.default_rng(0)
    knee_lo, knee_hi = (-2.4, -0.3) if geo.knee_sign < 0 else (0.3, 2.4)
    tested = 0
    while tested < 200:
        q = np.array(
            [rng.uniform(-0.5, 0.5), rng.uniform(-1.2, 1.2), rng.uniform(knee_lo, knee_hi)]
        )
        if not legk.foot_below_hip(geo, q):
            continue  # outside the IK's documented domain
        tested += 1
        foot = legk.forward(geo, q)
        q_back = legk.inverse(geo, foot)
        assert q_back == pytest.approx(q, abs=1e-9)  # same branch -> same angles
        assert legk.forward(geo, q_back) == pytest.approx(foot, abs=1e-12)


def test_knee_points_the_configured_way(geo):
    q = legk.inverse(geo, np.array([0.0, geo.side * geo.hip_offset, -0.11]))
    knee_x = legk.knee_position(geo, q)[0]
    assert np.sign(knee_x) == geo.knee_sign  # backward knee -> knee behind hip


def test_cat_like_knees_point_inward():
    q = body.nominal_stance(SPEC)
    knees = body.knee_positions(SPEC, q, np.zeros(2))
    hips = np.array([body.hip_in_segment(SPEC, n) for n in LEGS])
    for name, k, h in zip(LEGS, knees, hips, strict=True):
        toward_middle = -np.sign(h[0])
        assert np.sign(k[0] - h[0]) == toward_middle, name


def test_unreachable_points_raise(geo):
    with pytest.raises(legk.UnreachableError):
        legk.inverse(geo, np.array([0.0, geo.side * geo.hip_offset, -0.5]))
    with pytest.raises(legk.UnreachableError):
        legk.inverse(geo, np.array([0.0, 0.0, 0.0]))


def test_jacobian_matches_small_motion(geo):
    q = np.array([0.1, 0.5, -1.0 * -geo.knee_sign])
    dq = np.array([1e-4, -2e-4, 1.5e-4])
    predicted = legk.jacobian(geo, q) @ dq
    actual = legk.forward(geo, q + dq) - legk.forward(geo, q)
    assert predicted == pytest.approx(actual, abs=1e-8)


def test_static_knee_torque_agrees_with_milestone1_budget():
    """Two independent methods (J^T F vs lever arm) must agree."""
    geo = legk.LegGeometry.from_spec(SPEC, "front_left")
    q = body.nominal_stance(SPEC)[0]
    trot = next(r for r in budget.torque_table(SPEC) if r.case.name == "trot")
    tau = legk.static_torques(geo, q, np.array([0.0, 0.0, -trot.foot_force]))
    assert abs(tau[2]) == pytest.approx(trot.knee_torque, rel=1e-6)
    assert tau[1] == pytest.approx(0.0, abs=1e-9)  # foot under hip -> no hip torque


def test_feet_under_hips_at_nominal_stance():
    feet = body.foot_positions(SPEC, body.nominal_stance(SPEC), np.zeros(2))
    assert feet[:, 2] == pytest.approx(-SPEC.legs.nominal_stance_height)
    assert np.abs(feet[:, 0]) == pytest.approx(SPEC.legs.hip_spacing_x / 2)


def test_spine_pitch_flexion_brings_front_feet_back_and_down():
    q = body.nominal_stance(SPEC)
    straight = body.foot_positions(SPEC, q, np.zeros(2))
    flexed = body.foot_positions(SPEC, q, np.array([0.0, 0.4]))
    assert flexed[0, 0] < straight[0, 0]
    assert flexed[2:] == pytest.approx(straight[2:])  # rear legs are on the root


def test_segments_never_collide_within_spine_limits():
    clearance, yaw, pitch = body.min_segment_clearance(SPEC, steps=25)
    assert clearance > 0.0015, f"segments within 1.5 mm at yaw={yaw:.2f}, pitch={pitch:.2f}"
    # the grid includes the corners of the limit box, where clearance is smallest
    assert (
        body.segment_clearance(SPEC, SPEC.spine_joints[0].upper, SPEC.spine_joints[1].upper)
        > 0.0015
    )


def test_previous_designs_would_have_collided():
    """Regression records: M2 (2 cm gap, ±30° yaw) and M4 (3 cm, ±26° yaw + ±35° pitch:
    an edge-edge overlap the original corner-only check missed)."""
    import dataclasses

    assert body.segment_clearance(dataclasses.replace(SPEC, spine_gap=0.02), -0.52, -0.61) < 0
    assert body.segment_clearance(SPEC, 0.45, 0.61) < 0


def test_knees_keep_clearance_at_full_spine_flexion():
    pitch_max = SPEC.spine_joints[1].upper
    assert body.knee_gap(SPEC, np.array([0.0, pitch_max])) > 0.04


def test_clamped_ik_projects_far_targets_onto_workspace_edge(geo):
    far = np.array([0.08, geo.side * geo.hip_offset, -0.12])  # beyond reach
    with pytest.raises(legk.UnreachableError):
        legk.inverse(geo, far)
    q = legk.inverse(geo, far, clamp=True)
    assert abs(q[2]) == pytest.approx(legk.MIN_KNEE_BEND)
    reached = legk.forward(geo, q)
    # same direction from the hip as requested
    assert np.arctan2(reached[0], -reached[2]) == pytest.approx(
        np.arctan2(far[0], -far[2]), abs=1e-6
    )
