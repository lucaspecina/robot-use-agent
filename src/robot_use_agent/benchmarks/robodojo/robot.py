"""The `robo` object on RoboDojo: what the model's code calls.

Everything here works in task space (where the gripper should be and how it's
turned); joint angles stay inside. A motion call blocks until the arm got there
(or couldn't) and returns what actually happened, as a result object, not an
exception: "not reached" is information the model's code can act on.

RULE: docstrings of public methods and result types ARE the model's documentation
(agent/prompt.py turns them into the API reference). Anything the model must not
see starts with `_`.

Motion and gripper logic follows PyRUA-Lean's robodojo_tools.py
(docs/research/pyrua-lean-kinematics-and-motion.md §3-5).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ...agent.images import to_png
from ...kinematics import arx_x5 as kin
from ...perception import camera as cam
from ...perception.locate import View, measure
from .env import CAMERAS, Env, EpisodeOver, status

# motion
JOINT_STEP_RAD = 0.15     # max joint change per action (one action moves a joint <= ~0.2 rad)
SETTLE_ACTIONS = 8        # extra actions at the end to let the arm settle
SETTLE_TOL_RAD = 0.01
ARRIVE_M, ARRIVE_DEG = 0.01, 5.0
NEAR_M, NEAR_DEG = 0.02, 8.0   # IK misses this small are accepted (with a note)
BLOCKED_M = 0.005              # arm ended this far short of the plan -> something in the way
# gripper (native value: 1 = open, 0 = closed)
GRIP_STILL = 0.004
GRIP_MAX_ACTIONS = 10
HOLD_MIN_OPENING = 0.01        # thin things (a coin, a key) stop the fingers at 0.01-0.05
GRIP_ZERO_M, GRIP_SPAN_M = 0.0023, 0.1091   # width = zero + span * opening (empirical fit)
OPEN_FOR_HALF_TURN = 0.9
# home
HOME_LIFT_BELOW = 1.0
HOME_TOL_RAD = 0.01
HOME_MAX_ACTIONS = 25


@dataclass(frozen=True)
class ArmState:
    """One arm: grasp point, gripper angles, gripper opening, joints."""
    tcp_pos: list[float]       # grasp point [x, y, z], m
    pitch: float               # deg: 0 level, 90 pointing down
    yaw: float                 # deg: 0 away from the robot, +90 towards its left
    roll: float                # deg
    gripper: float             # opening reading: 1 open, 0 closed
    joints: list[float]        # rad


@dataclass(frozen=True)
class State:
    """Both arms and the step budget."""
    left: ArmState
    right: ArmState
    step: int                  # native actions used so far
    step_limit: int | None     # the episode ends when step reaches this


@dataclass(frozen=True)
class Move:
    """What a move_to did. `reached` = within 1 cm and 5 deg of the target."""
    arm: str
    reached: bool
    final_xyz: list[float]
    dist_to_target_m: float
    orientation_error_deg: float
    pitch: float
    yaw: float
    roll: float
    path: str | None           # "line", "joint", or None if nothing moved
    blocked: bool              # stopped short of the plan: something is in the way
    ik_error: str | None       # why the pose was refused, with reachable alternatives
    note: str | None
    steps_used: int


@dataclass(frozen=True)
class Gripper:
    """What set_gripper did. `holding` only says something stopped the fingers."""
    arm: str
    commanded: str             # "closed" or "open"
    opening: float             # 1 open, 0 closed
    holding: bool
    width_m: float | None      # distance between the fingers when holding
    steps_used: int


@dataclass(frozen=True)
class Home:
    """What home did."""
    arm: str
    reached: bool
    max_joint_error_rad: float
    steps_used: int


@dataclass(frozen=True)
class ObjectSight:
    """Where locate found the object. Heights from one view (views == 1) are a guess."""
    found: bool
    center_xyz: list[float] | None   # middle of the object, m
    top_z: float | None              # highest point, m
    height_m: float | None
    length_m: float | None           # long side of the footprint
    width_m: float | None            # short side
    long_axis_deg: float | None      # direction of the long side, from +x, in [-90, 90)
    grasp_yaw: float | None          # yaw for move_to(..., pitch=90) that closes across the short side
    score: float | None              # segmenter confidence; below ~0.4 is suspicious
    views: int                       # cameras that agreed on the shape
    camera: str
    note: str | None


@dataclass(frozen=True)
class Segment:
    """A segmentation result: where the object's mask is in the image."""
    found: bool
    centroid: tuple[int, int] | None  # (row, col)
    area_px: int
    score: float | None
    camera: str


@dataclass(frozen=True)
class SeenPoint:
    """The table point a pixel sees."""
    xyz: list[float] | None
    camera: str
    note: str | None


RESULT_TYPES = (State, ArmState, Move, Gripper, Home, ObjectSight, Segment, SeenPoint)


def _r(x, n=4):
    return [round(float(v), n) for v in x]


class RoboDojoRobot:
    """Two ARX-X5 arms on a table, each with a parallel gripper.

    Frames and units: metres and degrees. x runs across the table (the left arm is at
    negative x), y points away from the robot, z is up. The table top is at z = 0.765;
    the arm bases are at x = -0.30 / +0.30, y = -0.45.

    Positions you give to move_to are the GRASP POINT: the middle of the finger pads.
    Gripper orientation: pitch 0 = level, 90 = pointing straight down; yaw 0 = pointing
    away from the robot, +90 = towards the robot's left; roll turns the fingers. Pointing
    straight down, the fingers close along the line at `yaw` degrees from +x.

    Every motion spends native actions from the episode's budget (see state().step and
    step_limit); the episode ends when it is spent. Cameras: 'cam_head' (fixed, above the
    robot, looking at the table), 'cam_left_wrist', 'cam_right_wrist' (on each gripper).
    """

    ARMS = ("left", "right")
    CLOSE = 1
    OPEN = -1
    KEEP = 0

    def __init__(self, env: Env, segmenter=None):
        self._env = env
        self._seg = segmenter
        obs = env.observation()
        self._start_q = {a: np.asarray(obs["state"][f"{a}_arm_joint_state"], float).copy()
                         for a in self.ARMS}
        self._last_grip = {a: float(obs["state"][f"{a}_ee_joint_state"][0]) for a in self.ARMS}
        self._shown: list[str] = []
        self._task = str(obs.get("instruction", ""))

    @property
    def task(self) -> str:
        """The task instruction, generated by the benchmark for this layout: authoritative."""
        return self._task

    # --- state and images --------------------------------------------------------------------

    def _obs(self) -> dict:
        return self._env.observation()

    def _q(self, arm: str, obs: dict | None = None) -> np.ndarray:
        obs = obs or self._obs()
        return np.asarray(obs["state"][f"{arm}_arm_joint_state"], float)

    def _opening(self, arm: str, obs: dict | None = None) -> float:
        obs = obs or self._obs()
        return float(obs["state"][f"{arm}_ee_joint_state"][0])

    def _arm_state(self, arm: str, obs: dict) -> ArmState:
        q = self._q(arm, obs)
        T = kin.fk(arm, q)
        pitch, yaw, roll = kin.angles(T[:3, :3])
        return ArmState(tcp_pos=_r(kin.tcp(T)), pitch=round(pitch, 2), yaw=round(yaw, 2),
                        roll=round(roll, 2), gripper=round(self._opening(arm, obs), 4),
                        joints=_r(q))

    def state(self) -> State:
        """Both arms now: grasp point, angles, gripper opening, joints; and the step budget."""
        obs = self._obs()
        step, limit = status(obs)
        return State(left=self._arm_state("left", obs), right=self._arm_state("right", obs),
                     step=step, step_limit=limit)

    def image(self, camera: str = "cam_head") -> np.ndarray:
        """The current RGB image of a camera, as a (480, 640, 3) uint8 array, for your own analysis."""
        self._check_camera(camera)
        return np.asarray(self._obs()["vision"][camera]["color"])[..., :3].copy()

    def show(self, camera: str = "cam_head") -> None:
        """Attach the current image of `camera` to this call's result, so you can see it."""
        self._check_camera(camera)
        if camera not in self._shown:
            self._shown.append(camera)

    def _take_shown_images(self) -> list[tuple[str, bytes]]:
        """For the agent loop: the images show() asked for since the last call, as PNG."""
        names, self._shown = self._shown, []
        obs = self._obs()
        return [(n, to_png(np.asarray(obs["vision"][n]["color"])[..., :3])) for n in names]

    def _check_camera(self, camera: str) -> None:
        if camera not in CAMERAS:
            raise ValueError(f"unknown camera {camera!r}; cameras: {', '.join(CAMERAS)}")

    # --- low level: one action -----------------------------------------------------------------

    def _keep(self, arm: str, obs: dict) -> float:
        """Gripper value that keeps what the gripper is doing: re-send the last command.

        Not the measured opening: commanding the opening a held object leaves takes the
        squeeze off, and objects slip out (PyRUA-Lean measured 6-10% drops per motion).
        """
        last, now = self._last_grip[arm], self._opening(arm, obs)
        if last <= 0.05:
            return now if now >= 0.95 else 0.0
        if abs(now - last) <= 0.08:
            return last
        return 0.0 if now < last else now

    def _act(self, targets: dict[str, np.ndarray], grips: dict[str, float]) -> dict:
        """Send one action for BOTH arms (RoboDojo needs every key). Returns the next obs."""
        obs = self._obs()
        action = {}
        for arm in self.ARMS:
            q = targets.get(arm)
            action[f"{arm}_arm_joint_state"] = _r(q if q is not None else self._q(arm, obs), 6)
            g = grips.get(arm)
            g = self._keep(arm, obs) if g is None else g
            action[f"{arm}_ee_joint_state"] = [float(np.clip(g, 0, 1))]
            self._last_grip[arm] = action[f"{arm}_ee_joint_state"][0]
        return self._env.step(action)

    def _spent(self, obs: dict) -> bool:
        step, limit = status(obs)
        return self._env.over or (limit is not None and step >= limit)

    @staticmethod
    def _grip_value(gripper) -> float | None:
        if gripper in (None, 0):
            return None
        if gripper == 1:
            return 0.0
        if gripper == -1:
            return 1.0
        raise ValueError("gripper must be robo.CLOSE (1), robo.OPEN (-1) or robo.KEEP (0)")

    # --- motion --------------------------------------------------------------------------------

    def move_to(self, xyz, arm: str = "right", gripper: int = 0, pitch: float | None = None,
                yaw: float | None = None, roll: float | None = None, path: str = "auto") -> Move:
        """Move one arm's grasp point to world position `xyz` [x, y, z] (m), with an orientation.

        An angle left as None keeps its current value, so a position-only move doesn't turn
        the wrist. `gripper` is applied during the motion: robo.CLOSE to carry something,
        robo.OPEN, or robo.KEEP. `path`: "line" moves the grasp point in a straight line (or
        refuses); "joint" swings the joints; "auto" tries the line, then the swing. Use
        "line" near objects. A pose out of reach moves nothing: `ik_error` says why and
        names reachable poses nearby. A line moves about 2 cm or 8 deg per native action.
        """
        if arm not in self.ARMS:
            raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")
        if path not in ("auto", "line", "joint"):
            raise ValueError("path must be 'auto', 'line' or 'joint'")
        xyz = np.asarray(xyz, float).reshape(3)
        grip = self._grip_value(gripper)
        obs = self._obs()
        q = self._q(arm, obs)
        T = kin.fk(arm, q)
        p0, y0, r0 = kin.angles(T[:3, :3])
        angles = (p0 if pitch is None else pitch, y0 if yaw is None else yaw,
                  r0 if roll is None else roll)

        # the fingers are symmetric: with an empty open gripper, roll + 180 is the same grasp
        options = [angles]
        empty = self._opening(arm, obs) >= OPEN_FOR_HALF_TURN and grip != 0.0
        if empty:
            options.append((angles[0], angles[1], angles[2] + 180.0))

        plans = []
        for a in options:
            R = kin.orientation(*a)
            sol = kin.best_solution(arm, xyz, R, q, extra_seeds=[self._start_q[arm]])
            near = (not sol.ok and not sol.collides and sol.pos_err_m <= NEAR_M
                    and sol.rot_err_deg <= NEAR_DEG)
            if sol.ok and not sol.collides or near:
                plans.append((near, float(np.sum(np.abs(sol.q - q))), a, R, sol))
        if not plans:
            return self._refused(arm, xyz, angles, q, obs)
        near, _, angles, R, sol = min(plans, key=lambda p: (p[0], p[1]))
        note = None
        goal_xyz, goal_R = xyz, R
        if near:
            Tg = kin.fk(arm, sol.q)
            goal_xyz, goal_R = kin.tcp(Tg), Tg[:3, :3]
            note = (f"the exact pose is out of reach; went to the closest one, "
                    f"{sol.pos_err_m * 100:.1f} cm and {sol.rot_err_deg:.0f} deg away")

        waypoints, used = None, None
        if path in ("auto", "line"):
            line, reason = kin.line_path(arm, q, goal_xyz, goal_R)
            if reason is None:
                waypoints, used = line, "line"
            elif path == "line":
                return self._result(arm, xyz, R, None, False, f"refused: {reason}", note, 0)
        if waypoints is None:
            swing = [q + (sol.q - q) * t for t in np.linspace(0.1, 1.0, 10)]
            if any(kin.table_violations(arm, s) for s in swing):
                return self._result(arm, xyz, R, None, False,
                                    "refused: swinging the joints would hit the table; "
                                    "move up first", note, 0)
            waypoints, used = [sol.q], "joint"

        steps0, _ = status(obs)
        actions = kin.split_for_actions(q, waypoints, JOINT_STEP_RAD)
        try:
            for target in actions:
                obs = self._act({arm: target}, {arm: grip})
                if self._spent(obs):
                    break
            final = actions[-1]
            for _ in range(SETTLE_ACTIONS):
                if self._spent(obs) or np.max(np.abs(self._q(arm, obs) - final)) < SETTLE_TOL_RAD:
                    break
                obs = self._act({arm: final}, {arm: grip})
        except EpisodeOver:
            obs = self._obs()
        planned_tcp = kin.tcp(kin.fk(arm, actions[-1]))
        actual_tcp = kin.tcp(kin.fk(arm, self._q(arm, obs)))
        blocked = (not self._spent(obs)) and np.linalg.norm(actual_tcp - planned_tcp) > BLOCKED_M
        steps1, _ = status(obs)
        return self._result(arm, xyz, R, used, blocked, None, note, steps1 - steps0)

    def _result(self, arm, xyz, R, path, blocked, ik_error, note, steps) -> Move:
        obs = self._obs()
        T = kin.fk(arm, self._q(arm, obs))
        p = kin.tcp(T)
        dist = float(np.linalg.norm(p - xyz))
        rot = kin.rotation_error_deg(T[:3, :3], R)
        # fingers are symmetric: a roll 180 deg off is the same grasp
        rot = min(rot, kin.rotation_error_deg(T[:3, :3] @ kin.rot_x(math.pi), R))
        pitch, yaw, roll = kin.angles(T[:3, :3])
        return Move(arm=arm, reached=dist <= ARRIVE_M and rot <= ARRIVE_DEG and ik_error is None,
                    final_xyz=_r(p), dist_to_target_m=round(dist, 4),
                    orientation_error_deg=round(rot, 2), pitch=round(pitch, 2),
                    yaw=round(yaw, 2), roll=round(roll, 2), path=path, blocked=bool(blocked),
                    ik_error=ik_error, note=note, steps_used=int(steps))

    def _refused(self, arm, xyz, angles, q, obs) -> Move:
        R = kin.orientation(*angles)
        sol = kin.best_solution(arm, xyz, R, q, extra_seeds=[self._start_q[arm]])
        if sol.collides and sol.ok:
            msg = "every solution puts part of the arm into the table"
        else:
            msg = (f"out of reach: the closest pose the arm can take is "
                   f"{sol.pos_err_m:.3f} m and {sol.rot_err_deg:.0f} deg away")
        alternatives = []
        for p in (60, 45, 30, 0):  # a less steep pitch at the same position
            if p <= angles[0] - 5:
                r = kin.best_solution(arm, xyz, kin.orientation(p, angles[1], angles[2]), q)
                if r.ok and not r.collides:
                    alternatives.append(f"pitch={p} at this position")
                    break
        for dz in (-0.03, -0.06, -0.10, 0.03, 0.06):  # the same orientation higher or lower
            z = xyz[2] + dz
            if z > kin.TABLE_Z + 0.015:
                r = kin.best_solution(arm, [xyz[0], xyz[1], z], R, q)
                if r.ok and not r.collides:
                    alternatives.append(f"z={z:.3f} with this orientation")
                    break
        msg += ("; reachable instead: " + ", or ".join(alternatives) if alternatives
                else "; nothing close is reachable either: use the other arm or move the object")
        return self._result(arm, xyz, R, None, False, msg, None, 0)

    def set_gripper(self, arm: str, gripper: int, opening: float | None = None) -> Gripper:
        """Close (robo.CLOSE) or open (robo.OPEN) one gripper until the fingers stop.

        `opening` (0-1, with OPEN only) opens partway, e.g. to reach between close objects.
        After a close, `holding` says whether something stopped the fingers and `width_m`
        how wide it is; it does not prove it is the right object: check with a wrist camera.
        """
        if arm not in self.ARMS:
            raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")
        value = self._grip_value(gripper)
        if value is None:
            raise ValueError("set_gripper needs robo.CLOSE or robo.OPEN")
        if opening is not None:
            if value != 1.0 or not 0 < opening <= 1:
                raise ValueError("opening (0 < opening <= 1) goes with robo.OPEN")
            value = float(opening)
        obs = self._obs()
        steps0, _ = status(obs)
        before = self._opening(arm, obs)
        prev = before
        try:
            for i in range(GRIP_MAX_ACTIONS):
                obs = self._act({}, {arm: value})
                now = self._opening(arm, obs)
                if self._spent(obs) or (i >= 1 and abs(now - prev) < GRIP_STILL):
                    break
                prev = now
        except EpisodeOver:
            obs = self._obs()
        now = self._opening(arm, obs)
        closing = value == 0.0
        holding = closing and now > HOLD_MIN_OPENING
        steps1, _ = status(obs)
        return Gripper(arm=arm, commanded="closed" if closing else "open", opening=round(now, 4),
                       holding=bool(holding),
                       width_m=round(GRIP_ZERO_M + GRIP_SPAN_M * now, 4) if holding else None,
                       steps_used=steps1 - steps0)

    def home(self, arm: str = "both") -> Home:
        """Return an arm (or "both") to the joint angles it had when the episode started.

        It first lifts a low grasp point straight up a few cm, then swings back. Takes 5 to
        more than 10 native actions. Grippers keep their state: open them first if needed.
        """
        arms = self.ARMS if arm == "both" else (arm,)
        if any(a not in self.ARMS for a in arms):
            raise ValueError("arm must be 'left', 'right' or 'both'")
        obs = self._obs()
        steps0, _ = status(obs)
        try:
            for a in arms:  # lift first: a swing low over the table knocks things over
                q = self._q(a, obs)
                if np.max(np.abs(q - self._start_q[a])) <= HOME_TOL_RAD:
                    continue
                T = kin.fk(a, q)
                if kin.tcp(T)[2] < HOME_LIFT_BELOW:
                    for lift in (0.06, 0.04, 0.02):
                        line, reason = kin.line_path(a, q, kin.tcp(T) + [0, 0, lift], T[:3, :3])
                        if reason is None:
                            for target in kin.split_for_actions(q, line, JOINT_STEP_RAD):
                                obs = self._act({a: target}, {})
                                if self._spent(obs):
                                    raise EpisodeOver
                            break
            for _ in range(HOME_MAX_ACTIONS):
                err = max(np.max(np.abs(self._q(a, obs) - self._start_q[a])) for a in arms)
                if err <= HOME_TOL_RAD or self._spent(obs):
                    break
                obs = self._act({a: self._start_q[a] for a in arms}, {})
        except EpisodeOver:
            obs = self._obs()
        err = max(np.max(np.abs(self._q(a, obs) - self._start_q[a])) for a in arms)
        steps1, _ = status(obs)
        return Home(arm=arm, reached=bool(err <= 0.05), max_joint_error_rad=round(float(err), 4),
                    steps_used=steps1 - steps0)

    # --- perception ----------------------------------------------------------------------------

    def _camera(self, camera: str, obs: dict) -> cam.Camera:
        if camera == "cam_head":
            return cam.head_camera()
        arm = "left" if camera == "cam_left_wrist" else "right"
        return cam.wrist_camera(arm, obs["state"][f"{arm}_ee_pose"])

    def _segment(self, camera: str, obs: dict, text: str | None = None, point=None,
                 min_score: float = 0.2):
        if self._seg is None:
            raise RuntimeError("no segmenter is loaded")
        image = np.asarray(obs["vision"][camera]["color"])[..., :3]
        return self._seg.segment(image, text=text, point=point, min_score=min_score)

    def segment(self, text_prompt: str, camera: str = "cam_head",
                min_score: float = 0.2) -> Segment:
        """Find an object by words in one camera image (SAM3): its mask's centroid, area, score.

        The segmenter returns its best match even when the object is hidden or absent:
        treat scores below about 0.4 with suspicion. Spatial words in the prompt don't help.
        """
        self._check_camera(camera)
        obs = self._obs()
        found, score, mask = self._segment(camera, obs, text=text_prompt, min_score=min_score)
        if not found:
            return Segment(False, None, 0, score, camera)
        rows, cols = np.nonzero(mask)
        return Segment(True, (int(rows.mean()), int(cols.mean())), int(mask.sum()),
                       round(float(score), 3), camera)

    def locate(self, text_prompt: str, camera: str = "cam_head",
               min_score: float = 0.2) -> ObjectSight:
        """Find an object by words and measure it in 3D from the colour cameras.

        The object is segmented in `camera`; the other cameras that see it settle its
        height. With views >= 2 readings are good to a few mm; with views == 1 the height
        is a guess (right for boxes, wrong for bowls and tapering things). For a precise
        reading, move a gripper about 9 cm above the object pointing down (pitch=90) and
        locate again. Only valid for objects standing on the table, and for the current
        scene: locate again after anything moved.
        """
        self._check_camera(camera)
        obs = self._obs()
        found, score, mask = self._segment(camera, obs, text=text_prompt, min_score=min_score)
        empty = dict(center_xyz=None, top_z=None, height_m=None, length_m=None, width_m=None,
                     long_axis_deg=None, grasp_yaw=None, views=0, camera=camera)
        if not found:
            return ObjectSight(found=False, score=score, note="not found", **empty)
        reading = View(self._camera(camera, obs), mask)
        others = []
        for other in CAMERAS:
            if other == camera:
                continue
            ok, _, m = self._segment(other, obs, text=text_prompt, min_score=min_score)
            if ok:
                others.append(View(self._camera(other, obs), m))
        res = measure(reading, others)
        if res is None:
            return ObjectSight(found=True, score=round(float(score), 3),
                               note="the mask is too small or flat to measure", **empty)
        if not cam.on_table(np.array(res.center_xyz[:2]), margin=0.02):
            return ObjectSight(found=True, score=round(float(score), 3),
                               note="what the mask shows is not on the table", **empty)
        note = None
        if res.views == 1:
            note = "only one camera sees it: its height is a guess"
        elif res.match is not None and res.match < 0.9:
            note = "the cameras agree only roughly"
        return ObjectSight(found=True, center_xyz=_r(res.center_xyz), top_z=round(res.top_z, 4),
                           height_m=round(res.height_m, 4), length_m=round(res.length_m, 4),
                           width_m=round(res.width_m, 4), long_axis_deg=round(res.long_axis_deg, 1),
                           grasp_yaw=round(res.grasp_yaw, 1), score=round(float(score), 3),
                           views=res.views, camera=camera, note=note)

    def back_project(self, row: int, col: int, camera: str = "cam_head") -> SeenPoint:
        """The point on the TABLE TOP that pixel (row, col) sees (not the top of an object there)."""
        self._check_camera(camera)
        obs = self._obs()
        c = self._camera(camera, obs)
        pts, valid = c.on_plane(np.array([row], float), np.array([col], float))
        if not valid[0] or not cam.on_table(pts[0, :2], margin=0.01):
            return SeenPoint(None, camera, "the pixel looks past the table")
        return SeenPoint(_r(pts[0]), camera, None)
