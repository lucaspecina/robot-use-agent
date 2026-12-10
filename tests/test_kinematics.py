"""Kinematics against poses the simulator reported (logged by PyRUA-Lean, tests/test_robodojo_motion.py)."""

import math

import numpy as np
import pytest

from robot_use_agent.kinematics import arx_x5 as kin

RECORDED = [
    ("left", [0, 0, 0, 0, 0, 0], [-0.299529, -0.3523, 0.9215, 0.707, 0, 0, 0.707214]),
    ("left", [-0.463398, 1.478828, 1.433324, -1.684324, 0.396853, 0.65755],
     [-0.187647, -0.251156, 1.079924, 0.743492, -0.295802, 0.598789, 0.034236]),
    ("left", [-0.992635, 1.840495, 1.219056, -0.865604, 0.10427, 0.155253],
     [-0.021588, -0.272402, 0.926642, 0.730915, -0.170437, 0.649313, 0.12291]),
    ("left", [0.050997, 0.215586, 0.163312, -0.364276, 0.171936, -0.743844],
     [-0.299566, -0.352105, 0.926144, 0.623485, -0.416651, -0.115607, 0.651386]),
    ("right", [0, 0, 0, 0, 0, 0], [0.300471, -0.3523, 0.9215, 0.707, 0, 0, 0.707214]),
    ("right", [4.589652, 0.134254, 1.759569, 1.221606, -1.130783, -0.163558],
     [-0.081483, -0.377174, 1.165678, 0.080724, -0.58861, -0.80436, 0.005223]),
    ("right", [-0.163935, 2.309968, 1.016312, 1.604508, -0.169491, -0.958521],
     [0.362536, -0.044351, 0.869725, 0.659467, -0.241512, -0.434965, 0.563543]),
    ("right", [-0.262874, 1.693729, 1.048803, -0.924472, -0.00046, 0.932941],
     [0.373659, -0.177829, 0.928281, 0.694764, -0.13139, 0.694625, 0.132421]),
]


@pytest.mark.parametrize("arm,q,pose", RECORDED)
def test_fk_reproduces_simulator_poses(arm, q, pose):
    T = kin.fk(arm, q)
    assert np.linalg.norm(T[:3, 3] - pose[:3]) < 0.001
    assert kin.rotation_error_deg(T[:3, :3], kin.rot_from_quat(pose[3:])) < 0.5


def test_start_pose_is_level_and_pointing_away():
    T = kin.fk("left", [0] * 6)
    assert kin.angles(T[:3, :3]) == pytest.approx((0, 0, 0), abs=0.1)
    assert kin.tcp(T) == pytest.approx((-0.2995, -0.2073, 0.9215), abs=1e-3)


def test_angles_invert_orientation():
    rng = np.random.default_rng(3)
    for _ in range(200):
        p, y, r = rng.uniform(-85, 85), rng.uniform(-179, 179), rng.uniform(-179, 179)
        assert kin.angles(kin.orientation(p, y, r)) == pytest.approx((p, y, r), abs=1e-6)


def test_pointing_down_fingers_close_along_yaw():
    down = kin.orientation(90, 30, 0)
    assert down[:, 0] == pytest.approx((0, 0, -1), abs=1e-9)
    line = (math.cos(math.radians(30)), math.sin(math.radians(30)), 0)
    assert abs(down[:, 1] @ line) == pytest.approx(1.0)
    assert kin.angles(down) == pytest.approx((90, 30, 0), abs=1e-6)


def test_quaternion_round_trip():
    R = kin.orientation(40, -70, 25)
    assert kin.rotation_error_deg(kin.rot_from_quat(kin.quat_wxyz(R)), R) < 1e-6


@pytest.mark.parametrize("arm,x", [("left", -0.2), ("right", 0.2)])
@pytest.mark.parametrize("yaw", [0.0, 45.0, 90.0])
def test_ik_solves_top_grasps_in_front_of_each_arm(arm, x, yaw):
    R = kin.orientation(90, yaw, 0)
    r = kin.best_solution(arm, (x, -0.15, 0.82), R, np.zeros(6))
    assert r.ok and not r.collides
    T = kin.fk(arm, r.q)
    assert np.linalg.norm(kin.tcp(T) - (x, -0.15, 0.82)) < 0.002


def test_ik_reports_unreachable_targets():
    r = kin.best_solution("left", (-0.3, 0.45, 1.3), kin.orientation(90, 0, 0), np.zeros(6))
    assert not r.ok


def test_line_path_is_continuous_and_split_steps_are_small():
    down = kin.orientation(90, 0, 0)
    q0 = kin.best_solution("left", (-0.2, -0.1, 0.95), down, np.zeros(6)).q
    target = np.array([-0.15, -0.05, 0.85])   # 5 cm across, 5 cm forward, 10 cm down
    path, reason = kin.line_path("left", q0, target, down)
    assert reason is None and len(path) >= 5
    actions = kin.split_for_actions(q0, path)
    steps = np.diff(np.vstack([q0, *actions]), axis=0)
    assert np.max(np.abs(steps)) <= 0.15 + 1e-9
    assert np.linalg.norm(kin.tcp(kin.fk("left", actions[-1])) - target) < 0.002
    # every waypoint is on the straight line
    start = kin.tcp(kin.fk("left", q0))
    for q in path:
        p = kin.tcp(kin.fk("left", q))
        off = np.linalg.norm(np.cross(p - start, target - start)) / np.linalg.norm(target - start)
        assert off < 0.003


def test_start_pose_sits_on_the_edge_of_reach():
    # documents why a line from the start fails and the swing fallback exists
    q0 = np.zeros(6)
    T0 = kin.fk("left", q0)
    p0, R0 = kin.tcp(T0), T0[:3, :3]
    assert not kin.best_solution("left", p0 + [0, 0.02, 0], R0, q0).ok
    assert kin.best_solution("left", p0 + [0, 0.10, 0], R0, q0).ok
