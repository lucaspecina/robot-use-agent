"""What the robot needs from "the simulator", whatever is behind it.

The `robo` object never talks to Isaac Sim directly. It talks to an `Env` with
two operations: read the latest observation, and send one action (which blocks
until the next observation comes back). On RoboDojo the Env is the XPolicyLab
bridge (bridge.py); in tests it is `FakeEnv` below, a few lines of kinematics
that behave like RoboDojo's joint control closely enough to test motion logic.

Observation format (RoboDojo, env_cfg arx_x5; docs/research/robodojo-xpolicylab-interface.md):

    obs["state"]["left_arm_joint_state"]   6 joint angles, rad (measured)
    obs["state"]["left_ee_joint_state"]    1 gripper value, 1 = open, 0 = closed
    obs["state"]["left_ee_pose"]           link6 pose [x, y, z, qw, qx, qy, qz]
    ... same for right ...
    obs["vision"]["cam_head"]["color"]     480x640x3 uint8 RGB (and the two wrists)
    obs["instruction"]                     the task in words
    obs["additional_info"]["rua"]          {"step": n, "step_limit": N}, added by our deploy.py
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from ...kinematics import arx_x5 as kin

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


class EpisodeOver(Exception):
    """The benchmark ended the episode (task solved, step budget spent, or reset)."""


class Env(Protocol):
    def observation(self) -> dict: ...
    def step(self, action: dict) -> dict: ...
    @property
    def over(self) -> bool: ...


def status(obs: dict) -> tuple[int, int | None]:
    info = (obs.get("additional_info") or {}).get("rua") or {}
    return int(info.get("step", 0)), info.get("step_limit")


class FakeEnv:
    """Kinematics-only stand-in for RoboDojo's joint control (no physics, no objects).

    One action moves each joint towards its target by at most 0.2 rad (RoboDojo:
    5 rad/s velocity limit x 0.04 s per action) and the gripper by at most 0.2.
    `blocked_below_z` makes the arm stop when the grasp point would go below it
    (a crude obstacle, to test blocked detection). `grip_stop` is the opening at
    which the fingers stop when closing (an object between them), or None.
    """

    def __init__(self, step_limit: int = 400, instruction: str = "do the task",
                 blocked_below_z: float | None = None, grip_stop: float | None = None):
        self.q = {arm: np.zeros(6) for arm in kin.ARMS}
        self.g = {arm: 1.0 for arm in kin.ARMS}
        self.step_count = 0
        self.step_limit = step_limit
        self.instruction = instruction
        self.blocked_below_z = blocked_below_z
        self.grip_stop = grip_stop
        self.actions: list[dict] = []
        self._over = False

    @property
    def over(self) -> bool:
        return self._over

    def observation(self) -> dict:
        state = {}
        for arm in kin.ARMS:
            T = kin.fk(arm, self.q[arm])
            state[f"{arm}_arm_joint_state"] = self.q[arm].copy()
            state[f"{arm}_ee_joint_state"] = np.array([self.g[arm]])
            state[f"{arm}_ee_pose"] = np.concatenate([T[:3, 3], kin.quat_wxyz(T[:3, :3])])
        image = np.full((480, 640, 3), 128, np.uint8)
        return {
            "state": state,
            "vision": {cam: {"color": image} for cam in CAMERAS},
            "instruction": self.instruction,
            "additional_info": {"rua": {"step": self.step_count, "step_limit": self.step_limit}},
        }

    def step(self, action: dict) -> dict:
        if self._over:
            raise EpisodeOver("the episode is over")
        for key in ("left_arm_joint_state", "right_arm_joint_state",
                    "left_ee_joint_state", "right_ee_joint_state"):
            if key not in action:
                raise KeyError(key)  # RoboDojo's joint path needs every arm, like this
        self.actions.append(action)
        for arm in kin.ARMS:
            target = np.asarray(action[f"{arm}_arm_joint_state"], float)
            new = self.q[arm] + np.clip(target - self.q[arm], -0.2, 0.2)
            new = np.clip(new, kin.JOINT_LIMITS[:, 0], kin.JOINT_LIMITS[:, 1])
            if self.blocked_below_z is not None:
                if kin.tcp(kin.fk(arm, new))[2] < self.blocked_below_z:
                    new = self.q[arm]  # something is in the way
            self.q[arm] = new
            g_target = float(np.clip(action[f"{arm}_ee_joint_state"][0], 0, 1))
            g = self.g[arm] + np.clip(g_target - self.g[arm], -0.2, 0.2)
            if self.grip_stop is not None and g < self.grip_stop and g_target < self.g[arm]:
                g = max(self.grip_stop, g)  # the fingers stop on the object
            self.g[arm] = g
        self.step_count += 1
        if self.step_count >= self.step_limit:
            self._over = True
        return self.observation()
