"""The robo API against a kinematics-only fake of RoboDojo's joint control."""

import numpy as np
import pytest

from robot_use_agent.benchmarks.robodojo.env import FakeEnv
from robot_use_agent.benchmarks.robodojo.robot import RoboDojoRobot
from robot_use_agent.kinematics import arx_x5 as kin


def test_state_at_start():
    robo = RoboDojoRobot(FakeEnv())
    s = robo.state()
    assert s.left.tcp_pos == pytest.approx([-0.2995, -0.2073, 0.9215], abs=1e-3)
    assert (s.left.pitch, s.left.yaw) == pytest.approx((0, 0), abs=0.1)
    assert s.left.gripper == 1.0 and s.step == 0


def test_move_to_top_down_reaches_and_reports():
    env = FakeEnv()
    robo = RoboDojoRobot(env)
    m = robo.move_to([0.15, -0.10, 0.90], arm="right", pitch=90, yaw=0)
    assert m.reached, m
    assert m.path in ("line", "joint") and not m.blocked and m.ik_error is None
    assert np.linalg.norm(np.array(m.final_xyz) - [0.15, -0.10, 0.90]) < 0.01
    assert m.steps_used == len(env.actions) > 0
    # every action sent both arms; the left arm was held still
    assert all(np.allclose(a["left_arm_joint_state"], 0) for a in env.actions)
    # no joint was asked to move more than 0.15 rad per action
    q = np.zeros(6)
    for a in env.actions:
        target = np.array(a["right_arm_joint_state"])
        assert np.max(np.abs(target - q)) <= 0.15 + 1e-6 or np.allclose(target, q, atol=0.2)
        q = target


def test_then_a_straight_line_down():
    robo = RoboDojoRobot(FakeEnv())
    robo.move_to([0.15, -0.10, 0.90], arm="right", pitch=90, yaw=0)
    m = robo.move_to([0.15, -0.10, 0.82], arm="right", path="line")
    assert m.reached and m.path == "line"
    assert m.pitch == pytest.approx(90, abs=1)   # orientation kept when angles are None


def test_unreachable_pose_moves_nothing_and_explains():
    env = FakeEnv()
    robo = RoboDojoRobot(env)
    m = robo.move_to([0.3, 0.45, 1.3], arm="right", pitch=90)
    assert not m.reached and m.ik_error and "out of reach" in m.ik_error
    assert env.actions == []


def test_blocked_motion_is_reported():
    env = FakeEnv(blocked_below_z=0.86)
    robo = RoboDojoRobot(env)
    robo.move_to([0.15, -0.10, 0.90], arm="right", pitch=90, yaw=0)
    m = robo.move_to([0.15, -0.10, 0.80], arm="right", path="line")
    assert not m.reached and m.blocked


def test_gripper_close_on_object_reports_holding_and_width():
    robo = RoboDojoRobot(FakeEnv(grip_stop=0.3))
    g = robo.set_gripper("left", robo.CLOSE)
    assert g.holding and g.commanded == "closed"
    assert g.width_m == pytest.approx(0.0023 + 0.1091 * g.opening, abs=1e-4)
    g = robo.set_gripper("left", robo.OPEN)
    assert g.opening == pytest.approx(1.0) and not g.holding


def test_gripper_close_on_nothing():
    g = RoboDojoRobot(FakeEnv()).set_gripper("right", RoboDojoRobot.CLOSE)
    assert not g.holding and g.opening == pytest.approx(0.0)


def test_keep_re_sends_close_while_moving_the_other_arm():
    env = FakeEnv(grip_stop=0.3)
    robo = RoboDojoRobot(env)
    robo.set_gripper("left", robo.CLOSE)
    n = len(env.actions)
    robo.move_to([0.15, -0.10, 0.90], arm="right", pitch=90)
    assert all(a["left_ee_joint_state"][0] == 0.0 for a in env.actions[n:])


def test_home_returns_to_start():
    env = FakeEnv()
    robo = RoboDojoRobot(env)
    robo.move_to([0.15, -0.10, 0.85], arm="right", pitch=90)
    h = robo.home("both")
    assert h.reached and h.max_joint_error_rad <= 0.05
    assert np.allclose(env.q["right"], 0, atol=0.05)


def test_budget_runs_out_mid_motion():
    env = FakeEnv(step_limit=3)
    robo = RoboDojoRobot(env)
    m = robo.move_to([0.15, -0.10, 0.90], arm="right", pitch=90)
    assert not m.reached and m.steps_used == 3 and env.over


def test_bad_arguments_raise():
    robo = RoboDojoRobot(FakeEnv())
    with pytest.raises(ValueError):
        robo.move_to([0, 0, 1], arm="middle")
    with pytest.raises(ValueError):
        robo.set_gripper("left", 5)
    with pytest.raises(ValueError):
        robo.show("cam_back")


def test_back_project_hits_the_table():
    robo = RoboDojoRobot(FakeEnv())
    p = robo.back_project(300, 320, "cam_head")
    assert p.xyz is not None and p.xyz[2] == pytest.approx(kin.TABLE_Z)
