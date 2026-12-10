"""Kinematics of RoboDojo's two ARX-X5 arms: joints <-> gripper pose.

Two directions:

- forward kinematics (FK): six joint angles -> where the gripper is. Easy: walk
  the chain of joints, each one a fixed offset then a rotation about its axis.
- inverse kinematics (IK): where we want the gripper -> six joint angles. Hard:
  there's no closed formula in general, several answers can exist, or none.

How we do IK (damped least squares, the standard numerical method): start from
the current joints, ask "if I nudge each joint a little, how does the gripper
move?" (that table is the Jacobian), solve for the nudge that best reduces the
error, take a small step, repeat. "Damped" adds a small penalty on big steps so
it stays calm near poses where the arm loses a direction of motion (singularities).

Why not RoboDojo's own `ee` action (it has IK built in, with cuRobo)? It solves
each target from 32 random seeds with no continuity with the current joints, so
a target near a branch boundary can make the arm swing wildly, and a failed
solve still costs an action. Doing IK ourselves, seeded from the current joints,
keeps the motion smooth. (docs/research/pyrua-lean-kinematics-and-motion.md §7.2)

Constants (joint chain from X5A.urdf, fitted bases, measured joint limits) as in
PyRUA-Lean's robodojo_kinematics.py (Apache-2.0).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

ARMS = ("left", "right")

#: Joint origins (xyz, rpy) and rotation axes of joint1..joint6 (X5A.urdf).
CHAIN = (
    ((0.0, 0.0, 0.0605), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.02, 0.0, 0.04), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ((-0.264, 0.0, 0.0), (3.1416, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ((0.245, 0.0, -0.056), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ((0.06775, 0.0005, -0.0865), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.02895, 0.0, 0.0865), (-3.1416, 0.0, 0.0), (1.0, 0.0, 0.0)),
)
#: What the simulator really allows (measured by PyRUA-Lean; the URDF says +-10 rad).
JOINT_LIMITS = np.array([(-3.1, 3.1), (-0.2, 3.1), (0.0, 3.1),
                         (-1.75, 1.75), (-1.52, 1.52), (-3.1, 3.1)])
#: Arm bases in the world: position and yaw (fitted to logged poses: 90.017 deg, not 90).
BASES = {"left": ((-0.3, -0.45, 0.765), 1.5710982518),
         "right": ((0.3, -0.45, 0.765), 1.5710982518)}
TABLE_Z = 0.765
TABLE_X, TABLE_Y = (-0.70, 0.70), (-0.60, 0.50)
#: The grasp point: middle of the finger pads, 0.145 m along link6's x axis.
#: The observation's `<arm>_ee_pose` is link6 itself, NOT this point.
TCP_OFFSET = 0.145
TIP_OFFSET = 0.158  # fingertips, for the table check


# --- rotations -------------------------------------------------------------------------------

def rot_x(a): c, s = math.cos(a), math.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def rot_y(a): c, s = math.cos(a), math.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def rot_z(a): c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def axis_angle(axis, angle) -> np.ndarray:
    x, y, z = axis
    c, s, C = math.cos(angle), math.sin(angle), 1 - math.cos(angle)
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def rotvec(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> rotation vector (axis * angle). Same as PyRUA-Lean's, near 180 degrees too."""
    angle = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2)))
    if angle < 1e-9:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s = math.sin(angle)
    if s < 1e-6:  # near pi the antisymmetric part vanishes: axis from the diagonal
        axis = np.sqrt(np.maximum(np.diag(R) + 1.0, 0.0) / 2.0)
        axis = axis * np.sign(w + (w == 0))
        return axis / np.linalg.norm(axis) * angle
    return w / (2 * s) * angle


def rotation_error_deg(Ra, Rb) -> float:
    return math.degrees(np.linalg.norm(rotvec(Ra @ Rb.T)))


def quat_wxyz(R: np.ndarray) -> np.ndarray:
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1 + R[i, i] - R[j, j] - R[k, k]) * 2
        q = [0.0] * 4
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.array(q)
    return q if q[0] >= 0 else -q


def rot_from_quat(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


# --- pitch / yaw / roll: the angles the model talks in ----------------------------------------

def orientation(pitch: float, yaw: float, roll: float) -> np.ndarray:
    """Gripper rotation from degrees. R = Rz(90 + yaw) Ry(pitch) Rx(roll).

    pitch 0 = level, 90 = pointing straight down; yaw 0 = pointing away from the
    robot (+y), +90 = towards the robot's left (-x); roll turns the fingers.
    All zero is the start pose.
    """
    return rot_z(math.radians(90 + yaw)) @ rot_y(math.radians(pitch)) @ rot_x(math.radians(roll))


def angles(R: np.ndarray) -> tuple[float, float, float]:
    """Inverse of `orientation`. Pointing straight down, yaw and roll turn about the
    same axis, so the heading goes in yaw and roll is 0 (else the numbers jump)."""
    x = R[:, 0]
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -x[2]))))
    if abs(abs(pitch) - 90) < 1.0:
        jaw = R[:, 1]
        yaw = math.degrees(math.atan2(-jaw[1], -jaw[0]))
        return pitch, (yaw + 180) % 360 - 180, 0.0
    yaw = math.degrees(math.atan2(x[1], x[0])) - 90
    yaw = (yaw + 180) % 360 - 180
    rest = orientation(pitch, yaw, 0.0).T @ R
    roll = math.degrees(math.atan2(rest[2, 1], rest[1, 1]))
    return pitch, yaw, roll


# --- forward kinematics ----------------------------------------------------------------------

_ORIGINS = []
for xyz, rpy, axis in CHAIN:
    T = np.eye(4)
    T[:3, :3] = rot_z(rpy[2]) @ rot_y(rpy[1]) @ rot_x(rpy[0])
    T[:3, 3] = xyz
    _ORIGINS.append((T, np.array(axis, float)))


def base(arm: str) -> np.ndarray:
    pos, yaw = BASES[arm]
    T = np.eye(4)
    T[:3, :3] = rot_z(yaw)
    T[:3, 3] = pos
    return T


def frames(arm: str, q) -> list[np.ndarray]:
    """World pose of every joint frame after its rotation (the last one is link6)."""
    T = base(arm)
    out = []
    for (origin, axis), angle in zip(_ORIGINS, q):
        T = T @ origin
        R = np.eye(4)
        R[:3, :3] = axis_angle(axis, angle)
        T = T @ R
        out.append(T)
    return out


def fk(arm: str, q) -> np.ndarray:
    """link6 pose (4x4) for joints q: the frame RoboDojo reports as `<arm>_ee_pose`."""
    return frames(arm, q)[-1]


def tcp(T: np.ndarray, offset: float = TCP_OFFSET) -> np.ndarray:
    """The grasp point of a link6 pose."""
    return T[:3, 3] + T[:3, 0] * offset


def jacobian(arm: str, q, offset: float = TCP_OFFSET) -> np.ndarray:
    """6x6: how the grasp point (rows 0-2) and orientation (rows 3-5) move per joint."""
    fs = frames(arm, q)
    p = tcp(fs[-1], offset)
    J = np.zeros((6, 6))
    for i, (F, (_, axis)) in enumerate(zip(fs, _ORIGINS)):
        a = F[:3, :3] @ axis  # the joint's axis in world (unchanged by its own rotation)
        J[:3, i] = np.cross(a, p - F[:3, 3])
        J[3:, i] = a
    return J


def table_violations(arm: str, q) -> list[str]:
    """Parts of the arm below the table top (only the table: no self/object collisions)."""
    out = []
    fs = frames(arm, q)
    for i, F in enumerate(fs[1:], start=2):
        x, y, z = F[:3, 3]
        over = TABLE_X[0] - 0.03 <= x <= TABLE_X[1] + 0.03 and TABLE_Y[0] - 0.03 <= y <= TABLE_Y[1] + 0.03
        if over and z < TABLE_Z + 0.015:
            out.append(f"joint{i}")
    tip = tcp(fs[-1], TIP_OFFSET)
    tip_over = TABLE_X[0] - 0.03 <= tip[0] <= TABLE_X[1] + 0.03 and TABLE_Y[0] - 0.03 <= tip[1] <= TABLE_Y[1] + 0.03
    if tip_over and tip[2] < TABLE_Z + 0.002:  # same 3 cm margin past the edge as the joints
        out.append("fingertips")
    return out


# --- inverse kinematics ----------------------------------------------------------------------

@dataclass
class IKResult:
    q: np.ndarray
    pos_err_m: float
    rot_err_deg: float
    ok: bool          # within 2 mm and 1 degree
    collides: bool    # some part below the table top


def solve(arm: str, target_xyz, target_R, seed, iterations: int = 150, damping: float = 0.02,
          rot_weight: float = 0.2, max_step: float = 0.25,
          pos_tol: float = 0.002, rot_tol_deg: float = 1.0) -> IKResult:
    """Damped least squares from one seed. target_xyz is the GRASP POINT, target_R link6's rotation.

    rot_weight (metres per radian) says how much 1 rad of orientation error counts
    against 1 m of position error: with 0.2, 5 degrees ~ 1.7 cm.
    """
    q = np.array(seed, dtype=float)  # not clipped here: PyRUA-Lean clips after each step only
    target_xyz = np.asarray(target_xyz, float)
    W = np.diag([1, 1, 1, rot_weight, rot_weight, rot_weight])
    for _ in range(iterations):
        T = fk(arm, q)
        dp = target_xyz - tcp(T)
        dr = rotvec(target_R @ T[:3, :3].T)
        if np.linalg.norm(dp) < pos_tol / 4 and math.degrees(np.linalg.norm(dr)) < rot_tol_deg / 4:
            break
        J = W @ jacobian(arm, q)
        e = W @ np.concatenate([dp, dr])
        dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), e)
        norm = np.linalg.norm(dq)
        if norm > max_step:
            dq *= max_step / norm
        q = np.clip(q + dq, JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
    T = fk(arm, q)
    pos_err = float(np.linalg.norm(target_xyz - tcp(T)))
    rot_err = rotation_error_deg(target_R, T[:3, :3])
    return IKResult(q, pos_err, rot_err, pos_err <= pos_tol and rot_err <= rot_tol_deg,
                    bool(table_violations(arm, q)))


JOINT_COST = np.array([2, 2, 1.5, 1, 1, 0.5])  # moving the shoulder costs more than the wrist


def best_solution(arm: str, target_xyz, target_R, current, extra_seeds=()) -> IKResult:
    """Try several seeds; among good solutions, pick the one closest to the current joints."""
    current = np.asarray(current, float)
    seeds = [current]
    for flip in (math.pi, -math.pi):  # the fingers are symmetric: the wrist half turn
        s = current.copy()
        s[5] += flip
        if JOINT_LIMITS[5, 0] <= s[5] <= JOINT_LIMITS[5, 1]:
            seeds.append(s)
    seeds += [np.asarray(s, float) for s in extra_seeds]
    rng = np.random.default_rng(0)  # deterministic
    seeds += [current + rng.normal(0, 0.6, 6) for _ in range(6)]
    results = [solve(arm, target_xyz, target_R, s) for s in seeds]
    good = [r for r in results if r.ok and not r.collides]
    if good:
        return min(good, key=lambda r: float(np.sum(JOINT_COST * np.abs(r.q - current))))
    return min(results, key=lambda r: (r.collides, r.pos_err_m + 0.1 * math.radians(r.rot_err_deg)))


def slerp(Ra: np.ndarray, Rb: np.ndarray, t: float) -> np.ndarray:
    v = rotvec(Rb @ Ra.T)
    angle = np.linalg.norm(v)
    if angle < 1e-12:
        return Ra.copy()
    return axis_angle(v / angle, angle * t) @ Ra


def line_path(arm: str, q_start, target_xyz, target_R, step_m: float = 0.02,
              step_deg: float = 8.0, max_jump: float = 0.6):
    """Joint waypoints for a straight-line move of the grasp point (orientation slerped).

    Each waypoint is solved from the previous one, so the arm can't jump to another
    IK branch on the way. Returns (waypoints, None) or (waypoints_so_far, reason).

    Expect this to fail from the start pose: the arm starts fully folded on the edge
    of its reach, where even a 2 cm level move forward has no solution (10 cm does).
    The caller then swings in joint space instead (path="auto").
    """
    T0 = fk(arm, q_start)
    p0, R0 = tcp(T0), T0[:3, :3]
    dist = float(np.linalg.norm(np.asarray(target_xyz) - p0))
    turn = rotation_error_deg(target_R, R0)
    n = max(1, math.ceil(dist / step_m), math.ceil(turn / step_deg))
    q = np.asarray(q_start, float)
    path = []
    for i in range(1, n + 1):
        t = i / n
        r = solve(arm, p0 + (np.asarray(target_xyz) - p0) * t, slerp(R0, target_R, t), q)
        if not r.ok:
            return path, "the straight line leaves the arm's reach"
        if r.collides:
            return path, "the straight line passes through the table"
        if np.max(np.abs(r.q - q)) > max_jump:
            return path, "the straight line passes a singular pose (the wrist would flip)"
        q = r.q
        path.append(q)
    return path, None


def split_for_actions(q_from, waypoints, joint_step: float = 0.15) -> list[np.ndarray]:
    """Split a joint path so no joint moves more than `joint_step` rad per action.

    One RoboDojo action moves a joint at most ~0.2 rad (5 rad/s for 0.04 s), so a
    step of 0.15 is reachable inside one action: an arm that lags behind is then
    one that something blocked, not one that was asked too much.
    """
    out = []
    q = np.asarray(q_from, float)
    for w in waypoints:
        w = np.asarray(w, float)
        n = max(1, math.ceil(np.max(np.abs(w - q)) / joint_step))
        for i in range(1, n + 1):
            out.append(q + (w - q) * i / n)
        q = w
    return out
