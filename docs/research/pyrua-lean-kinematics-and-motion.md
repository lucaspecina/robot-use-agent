# PyRUA-Lean on RoboDojo: kinematics, motion and gripper

Research notes from reading the reference code (2026-11-20). Scope: how
PyRUA-Lean turns `move_to` / `set_gripper` / `home` / `state` into joint
actions for RoboDojo's two ARX-X5 arms, and how RoboDojo itself executes
`joint` and `ee` actions.

How to read this:

- Paths starting with `pyrua/` are under `third_party/pyrua-lean/`
  (commit `e754cf4`), `robodojo/` under `third_party/robodojo/` (`c3af1ac`),
  `xpl/` under `third_party/xpolicylab/` (`4e5aee2`). `file:line` points at the
  code as checked out.
- "Code says" = read in the code, not run. **Not verified** = not checked
  against a running simulator, the RoboDojo assets (not downloaded: no
  `Assets/Robots/x5/robot_config.yml`, `curobo.yml` or USD), the paper, or RPent
  (not in `third_party/`).
- Numbers that PyRUA-Lean says it *measured* in the simulator (sweeps,
  counts, fits) are its claims, quoted from its comments. Marked "per
  PyRUA-Lean".

---

## 0. The short version

- PyRUA-Lean does **not** use RoboDojo's `ee` action path. It solves IK itself,
  in numpy (damped least squares on the URDF chain), and sends **joint**
  actions (`action_type: joint`, `pyrua/integrations/xpolicylab/PyRUA_Lean/deploy.yml:10`).
- RoboDojo **does** do IK itself for `ee` actions, with cuRobo
  (`robodojo/src/eval_client/eval_env.py:407-424` →
  `robodojo/env/robot_manager/robot_manager.py:325-338` →
  `robodojo/env/planner_manager/curobo_planner.py:337-408`). PyRUA-Lean avoids
  it because "it swings the arm when its IK diverges"
  (`pyrua/src/pyrualean/hosts/robodojo_kinematics.py:15-16`).
- One native action = one `env.step` = 10 physics steps of 4 ms (0.04 s). A
  joint moves at most ~0.2 rad per action (velocity limit 5 rad/s). PyRUA-Lean
  plans so that no joint moves more than 0.15 rad per action.

---

## 1. Arm model, frames, units

### 1.1 Where the model comes from

- **URDF, hard-coded.** The 6 joint origins and axes of RoboDojo's
  `Assets/Robots/x5/X5A.urdf` are copied into a table `_CHAIN`
  (`pyrua/src/pyrualean/hosts/robodojo_kinematics.py:50-58`). No URDF is
  parsed at run time. Each joint origin is `Rz·Ry·Rx` of its `rpy`
  (`robodojo_kinematics.py:127-129`).
- I compared `_CHAIN` against a copy of `X5A.urdf` that ships inside
  XPolicyLab (`xpl/policy/Q0_Preview/controller/calibration/X5A.urdf:47-197`;
  its `provenance.json` says it comes from
  `RoboDojo/third_party/curobo/robot/x5_v2/X5A.urdf`). **The values match
  exactly.** Whether this is the same file as `Assets/Robots/x5/X5A.urdf`:
  not verified.

| joint | origin xyz (m) | origin rpy | axis |
|---|---|---|---|
| joint1 | (0, 0, 0.0605) | 0 | z |
| joint2 | (0.02, 0, 0.04) | 0 | y |
| joint3 | (-0.264, 0, 0) | (3.1416, 0, 0) | y |
| joint4 | (0.245, 0, -0.056) | 0 | y |
| joint5 | (0.06775, 0.0005, -0.0865) | 0 | z |
| joint6 | (0.02895, 0, 0.0865) | (-3.1416, 0, 0) | x |

The chain ends at `link6` (the wrist flange). The URDF also has the fingers:
prismatic `joint7` (+y of link6) and `joint8` (-y), 0..0.044 m each, origin
0.08657 m out along link6 x (`X5A.urdf:250-284`). PyRUA-Lean does not model
them in the IK.

### 1.2 Base poses (world)

- Fitted, `BASES` (`robodojo_kinematics.py:73-77`):
  - left: (x, y, z) = (-0.30, -0.45, 0.765), yaw 1.5710982518 rad
  - right: (+0.30, -0.45, 0.765), yaw 1.5710982518 rad
- How: fitted to 113 (joints, reported ee pose) pairs from four episodes;
  residual 0.00 mm / 0.000 deg, per PyRUA-Lean (`robodojo_kinematics.py:18-23`).
  The test file keeps 8 of those pairs
  (`pyrua/tests/test_robodojo_motion.py:19-52`).
- Matches RoboDojo's config: `default_root_pos: [-0.3, -0.45, 0.765]` /
  `[0.3, -0.45, 0.765]`, `default_root_rot: [0.707, 0, 0, 0.707]` (wxyz)
  (`robodojo/env_cfg/robot/dual_x5.yml:6-7,13-14`). Note the fitted yaw is
  90.017 deg, not 90: the reported start quaternion is `[0.707, 0, 0,
  0.707214]` (`test_robodojo_motion.py:20`), and 2·atan2(0.707214, 0.707)
  = 90.017 deg. Tiny, but it is why the start ee x is -0.2995, not -0.300.
- Base is a pure yaw (no tilt). The base transform is `Rz(yaw)` + translation
  (`robodojo_kinematics.py:131`).

### 1.3 Joint limits

`JOINT_LIMITS` (rad), `robodojo_kinematics.py:59-72`:

| joint | limit used by IK | why |
|---|---|---|
| 1 | (-3.1, 3.1) | turned the full ±3 rad in the sweep |
| 2 | (-0.2, 3.1) | stopped at -0.23 below the start |
| 3 | (0.0, 3.1) | stopped at -0.04 below the start |
| 4 | (-1.75, 1.75) | blocked by table / arm itself; reached -1.68 and +1.78 in other runs |
| 5 | (-1.52, 1.52) | stops at ±1.56 |
| 6 | (-3.1, 3.1) | turned the full ±3 rad |

- The URDF says ±10 rad (joint6 ±3.14) (`X5A.urdf:52,81,...,197`). The
  simulator stops joints earlier; PyRUA-Lean measured it with
  `pyrua/examples/robodojo_joint_limits.py` (each joint alone commanded to ±3
  rad for 30 actions). An IK solution with joint5 = -pi stopped at -1.55. All
  measured values per PyRUA-Lean; the real limits are probably in the USD
  (not downloaded, not verified).
- Start pose: all six joints at 0 (`robodojo/env/robot_manager/robot_config/x5.py:24-33`;
  `robodojo_tools.py:1353` "boot leaves both arms at their origin"). Fingers
  start at 0.044 (open).

### 1.4 Grasp point (TCP)

- `TCP_OFFSET = 0.145` m along **link6's +x** (`pyrua/src/pyrualean/robodojo.py:58-60`,
  re-exported at `robodojo_kinematics.py:86-88`). "The middle of the finger
  pads, which span 0.13 to 0.155 (finger meshes); RoboDojo's own robot config
  calls it `gripper_bias`."
- `tcp(pose) = p + R[:,0] * 0.145` (`robodojo_kinematics.py:159-162`).
- Fingertips: `TIP_OFFSET = 0.158` m (`robodojo_kinematics.py:89-90`), used for
  the table check.
- RoboDojo reads `gripper_bias` from `Assets/Robots/x5/robot_config.yml`
  (`robodojo/env/robot_manager/robot_class/x5.py:30`). The value 0.145 is
  confirmed independently by another XPolicyLab policy
  (`xpl/policy/Q0_Preview/controller/robot_geometry.py:10-11`). The asset file
  itself: not verified.

### 1.5 Frames, units, quaternions

- **World frame** = RoboDojo's per-environment frame (env origin subtracted:
  `robodojo/env/robot_manager/robot_manager.py:140-170`). x across the table
  (left arm at -x), y away from the robot, z up. Metres, radians for joints
  (`pyrua/src/pyrualean/robodojo.py:509-514`).
- Table top at z = 0.765. Table slab 1.4 × 1.1 m centred at y = -0.05
  (`robodojo/env_cfg/scene/default.yml:7-11`), so x ∈ [-0.70, 0.70],
  y ∈ [-0.60, 0.50] (`robodojo_kinematics.py:78-85`).
- **Reported `<arm>_ee_pose` = the pose of `link6`**, not the TCP: 7 numbers
  `[x, y, z, qw, qx, qy, qz]` (`robodojo_kinematics.py:21-22`; RoboDojo
  `get_real_endpose` returns the raw `ee_link` pose, no `delta_matrix`,
  `robot_manager.py:131-138,161`). That `ee_link` is `link6` comes from the
  fit; the asset config is not verified.
- **Quaternion order wxyz** everywhere (RoboDojo uses transforms3d).
  `quat_wxyz` returns w ≥ 0 (`robodojo_kinematics.py:165-184`);
  `rot_from_quat` normalises (`:187-199`).
- **Gripper frame**: link6 x = pointing direction (wrist → fingertips); the
  fingers close along link6 y. At the start both grippers point +y (away from
  the robot), level, fingers side by side (closing along world x)
  (`robodojo_kinematics.py:26-29`).

### 1.6 Orientation as pitch / yaw / roll (degrees)

- `R = Rz(90 + yaw) · Ry(pitch) · Rx(roll)` (`robodojo_kinematics.py:202-207`).
  - `pitch`: how far the pointing axis is below horizontal. 0 = level, +90 =
    straight down (Ry(+pitch) tips +x towards -z).
  - `yaw`: heading of the pointing axis on the table. 0 = +y (away from the
    robot), +90 = -x (robot's left), -90 = +x.
  - `roll`: turn of the fingers about the pointing axis, 0 = as at start.
  - Start pose = (0, 0, 0).
- Inverse `angles(R)` (`robodojo_kinematics.py:213-230`):
  `pitch = asin(-x_z)`, `yaw = atan2(x_y, x_x) - 90`, roll read from
  `orientation(pitch, yaw, 0)^T · R`. **Within 1 deg of vertical**, yaw and
  roll turn about the same axis; it reports the heading in `yaw` (from the
  jaw axis: `yaw = atan2(-jaw_y, -jaw_x)`) and roll = 0.
- Pointing straight down, the fingers close along the line at `yaw` deg from
  +x (counter-clockwise seen from above) (`pyrua/src/pyrualean/robodojo.py:516-525`,
  test `test_robodojo_motion.py:75-89`). That is what `locate().grasp_yaw`
  returns.
- The same conversion exists twice: numpy in the host (`angles`), pure Python
  in the client (`gripper_angles`, `pyrua/src/pyrualean/robodojo.py:430-452`).

---

## 2. IK algorithm

### 2.1 Single solve: damped least squares

`solve(arm, target, seed, offset=0.145, rot_weight=0.2, pos_tol=0.002,
rot_tol_deg=1.0, iterations=150)` (`robodojo_kinematics.py:301-346`):

- Target: a 4×4 pose of the **TCP point** (link6 rotation, TCP position).
- Jacobian: 6×6 world-frame geometric Jacobian of the point 0.145 m along
  link6 x (`jacobian`, `:258-269`): `J_v,i = a_i × (p - o_i)`, `J_w,i = a_i`.
- Error per iteration: `dp = p_target - p`, `dr = rotvec(R_target · R^T)`
  (world-frame rotation vector, `_rotvec` `:244-255`, handles angle ≈ pi).
- Weighting: rotation rows of J and error scaled by `rot_weight = 0.2` m/rad.
- Step: `Δq = J^T (J J^T + λ² I)^-1 e`, `λ = 0.02` (`:321,334`).
- Step norm clipped to 0.25 rad (`:335-337`).
- `q = clip(q + Δq, lo, hi)` with `JOINT_LIMITS` every iteration (`:338`).
- Early exit when pos err < 0.5 mm **and** rot err < 0.25 deg (a quarter of
  the tolerances) (`:329-330`).
- Result `IKResult(q, pos_err_m, rot_err_deg, ok, collides)` (`:272-278`):
  `ok = pos_err ≤ 2 mm and rot_err ≤ 1 deg`; `collides =` any table
  clearance violation (§2.3).
- Out of reach: DLS just settles on a least-squares compromise; `ok` is False
  and the closest q is returned. `rot_weight` decides the trade-off there.

### 2.2 Multi-seed: `best_solution`

`robodojo_kinematics.py:349-382`. Seeds, in order:

1. current joints;
2. current with joint6 ± pi (if inside joint6 limits): the "half turn";
3. `extra_seeds` (the caller passes the episode's start joints);
4. 6 random perturbations `cur + N(0, 0.6)` with a **fixed RNG seed 0**
   (deterministic).

Selection:

- Among `ok and not collides`: minimise weighted L1 joint distance from the
  current joints, weights `[2, 2, 1.5, 1, 1, 0.5]` (shoulder moves cost more).
- If none: the closest miss, sorted by `(collides, pos_err + 0.1 · rot_err_rad)`.

### 2.3 Table clearance check

`clearance_violations` (`robodojo_kinematics.py:281-298`):

- Joint frames 2..6 (link6 included) below `TABLE_Z + 0.015` while over the
  table extent (±3 cm margin) → violation.
- Fingertips (link6 + 0.158 along x) below `TABLE_Z + 0.002` over the table →
  violation.
- Only the table. No self-collision, no other arm, no objects.

### 2.4 Out of reach: near misses and suggestions

In `_plan` (`pyrua/src/pyrualean/hosts/robodojo_tools.py:292-324`):

- The pose itself is solved first (`best_solution` with the start joints as
  extra seed), so a refusal can say whether the **target** or only the
  **line** to it is the problem.
- **Near miss**: not `ok`, but within `NEAR_M = 0.02` m and `NEAR_DEG = 8`
  deg → accepted. The goal becomes the FK pose of the closest solution, and a
  `note` says how far off it is (`robodojo_tools.py:52-55,303-315`). Why: "in
  the first sweep 11 of 17 refused targets were within 2 cm and 7 degrees of a
  reachable pose" (per PyRUA-Lean).
- Every solution collides → refused, "every solution puts part of the arm into
  the table".
- Real miss → `ik_error = "out of reach: the closest pose the arm can take is
  X m and Y deg away"` (`:327-331`), plus **suggestions** from `_alternatives`
  (`:334-357`):
  - a less steep pitch at the same position: first of (60, 45, 30, 0) that is
    at least 5 deg below the asked pitch and solvable;
  - the same orientation higher or lower: first of dz ∈ (-0.03, -0.06, -0.10,
    +0.03, +0.06) with z > table + 0.015 that is solvable.
  - Each candidate runs a full `best_solution`. Appended as `"; reachable
    instead: pitch=45 at this position, or z=0.860 with this orientation"`,
    or `"; nothing close is reachable either: use the other arm or move the
    object"` (`:442-449`).

### 2.5 How the target pose is built

`_target` (`robodojo_tools.py:264-272`): any of pitch / yaw / roll left
`None` keeps its **current** value (read with `angles()` from FK of the
current joints). So a position-only `move_to` does not turn the wrist.

**Half-turn option** (`robodojo_tools.py:415-429`): the fingers are
symmetric, so the target with `roll + 180` is also planned, but only when the
gripper is empty (measured opening ≥ `OPEN_FOR_HALF_TURN = 0.9` and the
command is not close). Among the feasible options, pick by
`(is_near_miss, total |Δq|)`: an exact solution beats a near miss, then less
joint travel. Why only when empty: "172 of 3373 moves made holding something
arrived turned 180 degrees: pours tipped the wrong way, a laptop stood up
upside down" (per PyRUA-Lean, `:416-418`).

---

## 3. From `move_to` to joint actions

### 3.1 Call chain

`robo.move_to(...)` (`pyrua/src/pyrualean/robodojo.py:915-970`) validates
arguments and calls tool `move_pose` → `NativeToolkit.execute_tool`
(`pyrua/src/pyrualean/hosts/robodojo_native.py:230-253`) →
`robodojo_tools.move_pose` (`robodojo_tools.py:377-509`) → `_act` → `env.step`
→ on the XPolicyLab path `BridgeEnv.step` → `Bridge.step`
(`pyrua/src/pyrualean/hosts/xpolicylab_bridge.py:163-186,236-242`), which
hands one action to the policy server's `get_action` and blocks until the
client sends the next observation.

### 3.2 Paths (`path=` argument)

- `"line"`: `line_path` (`robodojo_kinematics.py:395-431`):
  - TCP interpolated linearly, orientation by slerp.
  - Number of waypoints `n = max(1, ceil(dist / 0.02), ceil(turn / 8 deg))`
    (`step_m = 0.02`, `step_deg = 8.0`).
  - Each waypoint solved with a **single** `solve` seeded from the previous
    waypoint's joints, so the arm cannot jump IK branch on the way.
  - Fails (returns waypoints so far + reason) if a waypoint is not `ok`
    ("the line leaves the arm's reach"), collides with the table, or any joint
    jumps > 0.6 rad between waypoints ("passes a singular pose (the wrist would
    flip)").
  - `path="line"` with a failing line → refused, nothing moves.
- `"joint"`: swing straight in joint space to the `best_solution` joints.
  Allowed only if 10 linearly interpolated joint configurations all clear the
  table (`_joint_path_clear`, `robodojo_tools.py:275-279`).
- `"auto"` (default): line first, joint swing if the line fails
  (`robodojo_tools.py:316-324`).
- Note: the docstrings say "waypoints every 2.5 cm" (`robodojo_tools.py:394`,
  `robodojo.py:930`), but the code uses 2 cm (`step_m=0.02`), and the
  knowledge text says 2 cm. The code wins.

### 3.3 Per-action step limit ("step clip")

`_followable` (`robodojo_tools.py:360-374`): each segment between waypoints
(or the single swing) is split linearly in joint space into
`ceil(max|Δq| / JOINT_STEP_RAD)` actions, `JOINT_STEP_RAD = 0.15` rad
(`:51`). So for each action: TCP moves ≤ 2 cm, rotation ≤ 8 deg, every
joint ≤ 0.15 rad.

Why 0.15: the simulator turns a joint about 0.2 rad per action
(`robodojo_tools.py:361-363`). RoboDojo's code agrees:
`velocity_limit_sim = 5.0` rad/s (`robodojo/env/robot_manager/robot_config/x5.py:41`)
× 0.04 s per action = 0.2 rad. So a waypoint ≤ 0.15 rad away is reached
inside one action, and an arm that falls behind is one that something
blocked.

### 3.4 Executing and waiting for convergence

`move_pose` (`robodojo_tools.py:472-489`):

1. One `_act` (= one `env.step` = one native action) per joint waypoint. No
   waiting between waypoints.
2. Then up to `SETTLE_ACTIONS = 8` more actions re-commanding the final
   joints, until max joint error < 0.01 rad (`:43,481-489`).
3. Stops early whenever the budget is spent (`_spent`, §3.6).
4. Result: `reached = dist(TCP, requested xyz) ≤ ARRIVE_M = 0.01` m **and**
   rotation error to the chosen goal ≤ `ARRIVE_DEG = 5` deg (`:45-46,490-502`).
5. **Blocked detection** (`:503-508`): TCP (FK of measured joints) more than
   5 mm from the TCP of the last planned joints, and budget not spent →
   `blocked = "the arm stopped short of the planned pose: something is in the
   way"`. Comment: "a joint lag of 0.03 rad is already ~1 cm at the grasp
   point (a press stalled 1.5 cm short read as no lag at all)".

### 3.5 What one action contains

`_act` (`robodojo_tools.py:181-202`) **always sends both arms**:

```python
action = {
  "left_arm_joint_state":  [6 floats, rad],   # moving arm: waypoint; other arm: its MEASURED joints
  "left_ee_joint_state":   [1 float, 0..1],   # gripper command (§4)
  "right_arm_joint_state": [6 floats, rad],
  "right_ee_joint_state":  [1 float, 0..1],
}
```

The arm not named is held at its current measured joints. A gripper without
an explicit command gets `_keep(...)` (§4.3). After the step it reads a fresh
observation and returns `info["status"]`.

Sending both arms is required, not just tidy: RoboDojo's joint path indexes
`action[key]` for every target robot without checking
(`robodojo/src/eval_client/eval_env.py:377-400`), so a missing arm would raise
a `KeyError`.

### 3.6 Budget tracking

- Every native action counts against the task's `step_lim` (200 to 1900
  depending on the task, e.g. `robodojo/task/RoboDojo/tasks/general_pickup.py:9`
  = 200, `imitate_sorting_sequence.py:15` = 1600).
- RoboDojo counts `take_action_cnt` **before** executing the action. Once it
  equals `step_lim`, further actions are silently skipped
  (`eval_env.py:368-371`).
- The adapter's `deploy.py` puts `{step: take_action_cnt[0], step_limit:
  step_lim, ...}` into every observation's `additional_info["pyrualean"]`
  (`pyrua/integrations/xpolicylab/PyRUA_Lean/deploy.py:42-67,99-101`). The
  bridge exposes it as `status` (`xpolicylab_bridge.py:75-79,149-156`). When
  the episode is over it sets `step_limit = step`, so everything reads as
  spent.
- `_spent(status)`: `step ≥ step_limit` (`robodojo_tools.py:237-241`). Every
  tool loop checks it after each action.
- After each stateful tool, `NativeToolkit` records a step and sets `truncated`
  if spent (`robodojo_native.py:102-105,122,249-253`). The client latches it
  (`pyrua/src/pyrualean/robodojo.py:1096-1108`), and the next motion call
  raises `EpisodeFinished("truncated")` (`pyrua/src/pyrualean/_robot.py:264-270`).
- RoboDojo ends the episode itself as soon as the task reward is > 1 - 1e-3,
  checked after every action (`eval_env.py:465,841-865`). Then
  `Bridge.step` raises `EpisodeOver` and `BridgeEnv.step` returns
  `done=True` (`xpolicylab_bridge.py:183-184,236-242`). So an episode can end
  in the middle of a motion.

### 3.7 What RoboDojo does with one joint action

`take_action_batch` → `process_control_info`
(`robodojo/src/eval_client/eval_env.py:358-465,475-560`):

- `interpolation_nums = collect_interval = 1 / (dt · collect_freq)` =
  1 / (0.004 · 25) = **10 physics steps** per action
  (`robodojo/env_cfg/sim/sim_config.yml:2`, `robodojo/env_cfg/arx_x5.yml:10`,
  `robodojo/env/observation_manager/obs_manager.py:43-48`).
- Steps 1..8: linear interpolation from the **measured** joints to the target,
  `alpha = (i+1)/9` (reaches 8/9 of the way). Steps 9..10: hold the target.
  Same scheme for the gripper scalar.
- Each physics step sets a PD position target (velocity target 0) on an
  implicit actuator: arm stiffness 4400, damping 40, effort 100, velocity
  limit 5 rad/s; gripper stiffness 2300, damping 100
  (`robodojo/env/robot_manager/robot_config/x5.py:37-52`). Robot gravity is
  off and self-collision is on (`x5.py:13,17`).
- **Physics only advances inside `take_action`.** While the LLM thinks, the
  world is frozen. Settling, waiting, or letting a scripted third arm move all
  cost actions.
- A key missing from a later `MetaControl` is filled with the previous command
  (`robodojo/env/robot_manager/control_manager.py:88-94`).

---

## 4. Gripper

### 4.1 Command

- Native value: `<arm>_ee_joint_state = [g]`, `g ∈ [0, 1]`, **1 = open, 0 =
  closed** (RoboDojo clips to [0, 1], `eval_env.py:386-400`).
- RoboDojo maps it to finger-joint metres with `gripper_scale` and
  `gripper_move.sign`, and drives the second finger through
  `mimic = val·m[1] + m[2]` (`eval_env.py:390-399`). The x5 values live in
  `Assets/Robots/x5/robot_config.yml` (not downloaded). XPolicyLab's Q0_Preview
  policy says `gripper_scale = (-0.01, 0.044)` m
  (`xpl/policy/Q0_Preview/controller/robot_geometry.py:14-15`): fully closed
  commands -1 cm, past the URDF's 0 limit, so the fingers squeeze. Not
  verified.
- API convention (signed, the opposite of the native one):
  `robo.CLOSE = 1`, `robo.OPEN = -1`, `robo.KEEP = 0`
  (`pyrua/src/pyrualean/robodojo.py:554-556`). Host mapping: `1 → 0.0`,
  `-1 → 1.0`, `0/None → keep` (`robodojo_tools.py:168-178`).

### 4.2 `set_gripper` → `grip` (a full stroke)

`robodojo_tools.py:512-563`:

- Both arms hold their measured joints. The command is repeated, one action
  each, until the opening changes less than `GRIP_STILL = 0.004` between two
  actions (after at least 2), or `GRIP_MAX_ACTIONS = 10`, or the budget is
  spent (`:48-49,540-549`).
- `opening=` (open only, 0 < opening ≤ 1) sends that value instead of 1.0
  for a partial opening (`:526-533`).
- Result fields: `arm, gripper ("closed"/"open"), opening, opening_before,
  holding, width_m, steps_used, status{step, step_limit}`.

### 4.3 KEEP: re-command the last command, not the measured opening

`_keep` (`robodojo_tools.py:216-234`), stored per arm by `_remember`
(`:205-213`):

- Last command ≤ 0.05 (closed) → send 0.0 again, unless measured ≥ 0.95
  (someone opened it) → follow the measured value.
- Else, if |measured - last| ≤ 0.08 → send last.
- Else → 0.0 if measured < last (it closed further), otherwise the measured
  value.
- Why: "commanding the opening a held object leaves takes the squeeze off (a
  held object was lost after the OTHER arm's motions 9.6 % of the time, after
  its own 6.1 %)" (per PyRUA-Lean).
- Note: `home`'s docstring says "each gripper commanded its measured
  opening" (`robodojo_tools.py:579-580`), but the code passes no grip, so it
  uses `_keep` too (`:616,628`). The code wins.

### 4.4 Holding detection and width

- After a close: `holding = opening > HOLD_MIN_OPENING = 0.01`
  (`robodojo_tools.py:124-128,551-552`). Closed on nothing reads 0.0 ("448
  closes in the sweeps read under 0.0025"). The threshold used to be 0.05,
  but "a coin, a key or a mug's handle stops them between 0.01 and 0.05, and
  47 such closes were reported as holding nothing" (per PyRUA-Lean).
- Width: `width_m = GRIP_ZERO_M + GRIP_SPAN_M · opening = 0.0023 + 0.1091 ·
  opening` (`:129-135,553`). It is an empirical fit, "within 0.5 mm" on 3.0 /
  3.5 cm cubes (faces and diagonals) and an 8 cm bottle. "The fingers' travel
  in the URDF, 0.088 m, is not the span: with it a 3.5 cm cube read 2.6 cm."
- `holding` only says *something* stopped the fingers. The API tells the
  model to confirm with the wrist camera (`robodojo.py:202-204,989-991`).

### 4.5 What the "opening" reading really is (my inference, not verified)

The observation's `<arm>_ee_joint_state` is **not a measured finger
position**. It is the last gripper *command* RoboDojo actually applied,
normalised back to 0..1 (`robodojo/env/observation_manager/obs_manager.py:188-214`,
which reads `control_manager.prev_control`). And each physics step that
command is rate-limited to at most 20 % of the gripper range from the
**measured** finger position (`process_gripper_val`, `gripper_eps=0.2`,
`robodojo/env/robot_manager/control_manager.py:22-34`).

So when an object blocks the fingers, the reading is roughly the true
opening minus 0.2. With Q0's `gripper_scale` (-0.01, 0.044) that gives
width ≈ 0.108 · reading + 0.0024 m, which is very close to PyRUA-Lean's fit
(0.1091, 0.0023). It explains why the URDF travel gave wrong widths.

Side effect, also inferred: the squeeze is capped at about 2300 N/m ×
0.0108 m ≈ 25 N per finger, whatever the object size. PyRUA-Lean's knowledge
text says the squeeze "grows with how far the object keeps them from
closing (about 23 N per cm per finger)"
(`pyrua/src/pyrualean/knowledge/robodojo_xpl_rgb-novla.md`). The two
disagree; worth checking in the simulator.

The arm joints (`<arm>_arm_joint_state`) and `<arm>_ee_pose` **are** measured
(`obs_manager.py:171-186`).

---

## 5. `home()`

`robodojo_tools.home` (`robodojo_tools.py:566-640`), API
`pyrua/src/pyrualean/robodojo.py:1025-1054`:

- **Stores**: the joint angles of both arms from the **first observation** of
  the episode (all zeros at boot). They are captured when the toolkit is built
  (`robodojo_native.py:196-200`, or `register` at `robodojo_tools.py:1358-1365`
  on the RPent path) and bound with `functools.partial`. Nothing else is
  stored: no pose, no gripper state.
- `arm = "left" | "right" | "both"` (default both).
- **Lift first** (`lift=True`): for each arm that is more than `tol` from its
  start and whose TCP is below `HOME_LIFT_BELOW = 1.0` m, try a straight-up
  `line_path` of `HOME_LIFT_M = 0.06` m (then 0.04, then 0.02), orientation
  kept, split by `_followable` (`:56-59,602-623`). Why: "one swing knocked a
  placed board off".
- **Swing**: each action commands the start joints **directly** (no
  waypoints, no IK, no clearance check). RoboDojo's interpolation and the
  0.2 rad/action velocity cap do the rest. It repeats until the max joint
  error ≤ `HOME_TOL_RAD = 0.01` or `HOME_MAX_ACTIONS = 25` swing actions or
  the budget is spent (`robodojo.py:61-64`, `robodojo_tools.py:624-631`).
  "A return from a short reach took 5, and of 135 returns in one sweep half
  were still under way after 10 (the limit then)."
- Grippers keep their last command (`_keep`). Arms not named hold.
- Returns `{arm, reached, max_joint_error_rad, steps_used, lifted_m?}`.
- Why it matters: RoboDojo counts 45 of its 54 tasks as solved only with
  both arms back (`pyrua/src/pyrualean/robodojo.py:18`, per PyRUA-Lean, not
  verified against the task checks).

---

## 6. Return types

Client-side frozen dataclasses (`pyrua/src/pyrualean/robodojo.py:72-254`),
built from the host's result dicts:

| type | fields |
|---|---|
| `ArmState` (`:72-102`) | `tcp_pos` (xyz, m), `pitch`, `yaw`, `roll` (deg, rounded to 0.01), `eef_pos` (link6 xyz), `eef_quat` (wxyz), `gripper` (0..1 reading, 1 = open), `joints` (6, rad) |
| `State` (`:105-128`) | `step` (recorded step index, 0 = initial), `task` (instruction), `left`, `right` (ArmState), `truncated`; `arm(name)` |
| `Move` (`:131-173`) | `arm`, `target_xyz`, `start_xyz`, `final_xyz`, `dist_to_target_m`, `orientation_error_deg`, `pitch`, `yaw`, `roll` (final), `reached`, `path` ("line"/"joint"/None), `ik_error`, `note`, `blocked` (bool), `steps_used`, `truncated` |
| `Gripper` (`:195-221`) | `arm`, `commanded` ("closed"/"open"), `opening`, `holding`, `width_m` (None after open), `steps_used`, `step`, `step_limit`, `truncated` |
| `Home` (`:176-192`) | `arm`, `reached`, `max_joint_error_rad`, `steps_used`, `truncated` (`lifted_m` is in the host dict but dropped) |
| `Pick` (`:224-254`) | `success` (heuristic), `instruction`, `chunks_used`, `left`/`right` (dicts: `start_eef_z`, `min_eef_z`, `peak_eef_z`, `peak_lift_m`, `start_gripper`, `final_gripper`), `monitored_arm`, `budget_exhausted`, `truncated`. VLA only; absent under `no-vla` (the deploy.yml setting) |

Details:

- `ArmState.tcp_pos` is computed client-side from `ee_pose` + 0.145 · R[:,0]
  (`robodojo.py:455-471`). A missing pose falls back to the origin with the
  identity quaternion.
- `Move.orientation_error_deg` is measured against the goal actually chosen
  (possibly the half-turned or near-miss pose), but `dist_to_target_m` against
  the **requested** xyz (`robodojo_tools.py:492-493`). A near miss of more
  than 1 cm therefore reads `reached=False`.
- The host's `move_pose` dict also has `target_angles` (`robodojo_tools.py:433-437`);
  the client drops it.
- No result carries task success (RoboDojo's regime;
  `robodojo.py:29-36,573`).

---

## 7. RoboDojo action format

### 7.1 Keys and dimensions (dual arm, `arx_x5`)

`validate_action_dict` (`robodojo/src/eval_client/eval_env.py:562-636`),
dims from `robodojo/env_cfg/robot/_robot_info.json:3-4` (`arm_dim [6, 6]`,
`ee_dim [1, 1]`):

| key | dim | meaning |
|---|---|---|
| `left_arm_joint_state`, `right_arm_joint_state` | 6 | joint position targets, rad (`joint` type) |
| `left_ee_joint_state`, `right_ee_joint_state` | 1 | gripper, 0 = closed, 1 = open (both types) |
| `left_ee_pose`, `right_ee_pose` | 7 | `[x, y, z, qw, qx, qy, qz]`, env-world frame (`ee` type) |
| `left_tcp_pose`, `right_tcp_pose`, `left_delta_ee_pose`, `right_delta_ee_pose` | 7 | accepted by validation, but **no code path uses them** |

- The action type is **inferred from the keys** (`get_action_type`,
  `eval_env.py:337-352`): `*_arm_joint_state` → `joint`, `*_ee_pose` → `ee`.
  Both present → `ValueError`. Only `tcp_pose` / `delta_ee_pose` →
  `ValueError` ("Cannot infer action type"). The `--action-type` CLI value
  only names result folders and the policy's config; it does not switch the
  client.
- Each value must be a 1-D array-like of exactly that length. Unknown keys →
  `ValueError`.
- Observation keys are the same names under `obs["state"]`:
  `{arm}_arm_joint_state` (measured), `{arm}_ee_joint_state` (§4.5),
  `{arm}_ee_pose` (measured link pose) (`obs_manager.py:171-214`; names from
  `robot_manager.py:340-344,552-577`).
- XPolicyLab's schema helper agrees on the key names
  (`xpl/utils/process_data.py:63-86`).
- PyRUA-Lean returns exactly one action per `get_action`
  (`xpolicylab_bridge.py:109-116`), and `deploy.py` takes them one by one
  (`deploy.py:103-111`). While the program thinks it returns
  `[{"pyrualean": "wait"}]` every `poll_s = 20` s; an empty list means "done".

### 7.2 The `ee` action type: RoboDojo's own IK (cuRobo)

Answer to the open question in `docs/project-context.md`: **yes, RoboDojo
does the IK itself, with cuRobo, inside the evaluation client.**

- `eval_env.py:407-424`: for each arm, `robot_manager.solve_ik(target_pose,
  env_idx, robot)`. On `"Success"` the joint solution becomes the arm target;
  on failure the arm key is left out, so the arm keeps its previous command
  (`control_manager.py:88-94`). **The action still counts against the
  budget**, and the gripper still moves.
- `robot_manager.solve_ik` (`robot_manager.py:325-338`): seeds from the
  current measured joints. The world target goes into the arm-base frame via
  `calculate_target_pose(base_pose, identity, target)` = `base⁻¹ · target`
  (`robodojo/utils/transformer.py:51-69`). With the default `trans="world"`
  no `delta_matrix` is applied.
- `CuroboPlanner.solve_ik_to_joint` (`curobo_planner.py:337-408`): adds
  `frame_bias` from `curobo.yml`, then cuRobo `InverseKinematics.solve_pose`
  with `return_seeds=1`. Config (`curobo_planner.py:525-539`):
  `num_seeds = 32`, `position_tolerance = 0.001`,
  `orientation_tolerance = 0.02` (unit not checked), self-collision check on.
  The scene is one 3 × 3 × 0.05 m table cuboid with its top at
  `0.74 - base_z` = -0.025 m in the base frame, i.e. world z 0.74, which is
  2.5 cm **below** the real table top 0.765 (`robot_manager.py:548`,
  `curobo_planner.py:486-503`).
- One planner is shared by both arms, keyed by `robot_name` "x5"
  (`robot_manager.py:51-52,539-550`). The per-arm base pose is passed in each
  call.
- The IK tool frame is `tool_frames[0]` of `Assets/Robots/x5/curobo.yml`. In
  XPolicyLab's Q0_Preview copy it is `link6` with `frame_bias [0, 0, 0]`
  (`xpl/policy/Q0_Preview/controller/calibration/curobo.yml`). If the asset
  matches (not verified), an `ee` action takes the **link6** pose (the same
  frame the observation reports), not the TCP.
- Why PyRUA-Lean avoids it (my reading of the code, plus its comment): the
  best-of-32-seeds solution has no continuity with the current joints, and
  the result is reached by linear joint interpolation inside one 0.04 s
  action. So a target near an IK branch boundary can make the arm swing
  through a large joint motion. "The simulator's own full-pose action path
  (`<arm>_ee_pose`) swings the arm when its IK diverges"
  (`robodojo_kinematics.py:15-16`, per PyRUA-Lean).
- RPent's position-only IK (`solve_ik_position`, which PyRUA-Lean also
  rejected): "an arm sent away and back to its starting position by
  `move_to` came back rotated by 47 to 52 degrees"
  (`robodojo_kinematics.py:11-16`). RPent is not in `third_party/`, so not
  verified.

---

## 8. Minimal clean reimplementation

### 8.1 Components

1. **Arm model**: `_CHAIN` (6 joints), `BASES`, `JOINT_LIMITS`, `TCP_OFFSET`,
   table box. Optionally parse the URDF instead of hard-coding, but keep the
   *measured* limits; the URDF ones are wrong.
2. **FK** (all joint frames, for the clearance check) and the **geometric
   Jacobian at the TCP point**.
3. **Rotation utilities**: wxyz quaternion ↔ matrix, rotation vector (robust
   near pi), rotation angle error, slerp.
4. **Orientation convention**: `R = Rz(90+yaw) Ry(pitch) Rx(roll)` and its
   inverse with the vertical special case (roll = 0 within 1 deg of
   straight up or down).
5. **IK**: DLS single solve with joint clipping + multi-seed `best_solution`
   (current, joint6 ± pi, start joints, 6 fixed-seed random seeds) choosing
   the minimum weighted joint distance among feasible solutions.
6. **Clearance check** against the table (joint frames and fingertips).
7. **Planner**: solve the goal first; near-miss acceptance; straight-line
   path with sequential IK and a branch-jump guard; joint-swing fallback with
   a joint-space clearance check; half-turn option only with an empty open
   gripper; reachable-alternative suggestions on failure.
8. **Executor**: split into ≤ 0.15 rad/joint actions; one dual-arm action dict
   per step (other arm = its measured joints; grippers = explicit or
   "keep last"); settle up to 8 actions; `reached` / `blocked`; stop when the
   budget is spent; handle the episode ending mid-motion.
9. **Gripper**: signed API → native 0/1; stroke loop until still; holding
   threshold; width fit; per-arm memory of the last command for KEEP.
10. **home**: start joints from the first observation; lift by 6/4/2 cm
    along a line; swing back with direct joint targets; tolerance and cap.
11. **Adapter**: `env.get_obs()`, `env.step(action) -> (obs, r, done, info)`
    with `info["status"] = {step, step_limit}`. On RoboDojo this is the
    XPolicyLab websocket bridge plus `deploy.py`, which adds step / step_limit
    to the observation.

### 8.2 Essential constants

| constant | value | where |
|---|---|---|
| base left / right | (∓0.30, -0.45, 0.765), yaw 1.5710982518 rad | `robodojo_kinematics.py:74-77` |
| joint limits | see §1.3 | `robodojo_kinematics.py:65-72` |
| `TCP_OFFSET` | 0.145 m along link6 +x | `robodojo.py:60` |
| `TIP_OFFSET` | 0.158 m | `robodojo_kinematics.py:90` |
| `TABLE_Z` | 0.765 m | `robodojo_kinematics.py:79` |
| table x / y | [-0.70, 0.70] / [-0.60, 0.50], margin 0.03 | `robodojo_kinematics.py:83-85` |
| clearance | frames > table + 0.015, tips > table + 0.002 | `robodojo_kinematics.py:293,296` |
| DLS | λ 0.02, rot weight 0.2 m/rad, max step 0.25 rad, 150 iters | `robodojo_kinematics.py:307-337` |
| IK tolerance | 2 mm, 1 deg (early stop at 0.5 mm, 0.25 deg) | `robodojo_kinematics.py:308-309,329` |
| seeds | current, j6 ± pi, start, 6 × N(0, 0.6) rng(0) | `robodojo_kinematics.py:366-374` |
| selection weights | [2, 2, 1.5, 1, 1, 0.5] | `robodojo_kinematics.py:380` |
| miss ranking | pos_err + 0.1 · rot_err_rad (collisions last) | `robodojo_kinematics.py:382` |
| line waypoints | 0.02 m or 8 deg; joint jump guard 0.6 rad | `robodojo_kinematics.py:401-402,427` |
| `JOINT_STEP_RAD` | 0.15 rad per action | `robodojo_tools.py:51` |
| `SETTLE_ACTIONS` | 8 (until err < 0.01 rad) | `robodojo_tools.py:43,485` |
| `ARRIVE_M` / `ARRIVE_DEG` | 0.01 m / 5 deg | `robodojo_tools.py:45-46` |
| blocked lag | > 5 mm TCP from planned | `robodojo_tools.py:507` |
| `NEAR_M` / `NEAR_DEG` | 0.02 m / 8 deg | `robodojo_tools.py:54-55` |
| `OPEN_FOR_HALF_TURN` | 0.9 | `robodojo_tools.py:123` |
| `GRIP_STILL` / `GRIP_MAX_ACTIONS` | 0.004 / 10 | `robodojo_tools.py:48-49` |
| `HOLD_MIN_OPENING` | 0.01 | `robodojo_tools.py:128` |
| width fit | 0.0023 + 0.1091 · opening (m) | `robodojo_tools.py:134-135` |
| keep thresholds | closed if last ≤ 0.05 (unless measured ≥ 0.95); follow band 0.08 | `robodojo_tools.py:230-234` |
| `HOME_LIFT_BELOW` / `HOME_LIFT_M` | 1.0 m / 0.06 m (then 0.04, 0.02) | `robodojo_tools.py:58-59,609` |
| `HOME_TOL_RAD` / `HOME_MAX_ACTIONS` | 0.01 rad / 25 | `robodojo.py:62-64` |
| RoboDojo action | 10 physics steps × 4 ms; ≈ 0.2 rad/joint max | `sim_config.yml:2`, `arx_x5.yml:10`, `x5.py:41` |

### 8.3 Gotchas they solved (and a few I found)

1. **Don't use RoboDojo's `ee` path, nor position-only IK.** cuRobo's
   best-of-seeds solution can swing the arm, a failed IK still costs an
   action, and RPent's position-only IK lets the wrist drift (47–52 deg after
   a round trip, per PyRUA-Lean).
2. **`ee_pose` is link6, not the TCP.** Add 0.145 m along link6 x. Commanding
   or reading the wrong frame puts the fingers 14.5 cm off.
3. **URDF joint limits (±10 rad) are not the simulator's.** Use measured
   limits, or the IK returns targets the arm cannot reach (joint5 stops at
   ±1.56).
4. **Fit the bases instead of trusting round numbers.** Yaw is 90.017 deg; the
   fit reproduces reported poses to 0.00 mm (per PyRUA-Lean).
5. **One action moves a joint ≤ ~0.2 rad.** Split motions to ≤ 0.15 rad per
   action, so a lagging arm means "blocked", not "slow". A 0.03 rad lag is
   already ~1 cm at the TCP.
6. **Physics is frozen between actions.** Settling, waiting for a third arm
   and opening an already-open gripper all spend budget.
7. **Always send both arms and both grippers.** RoboDojo's joint path raises
   `KeyError` otherwise. Hold the idle arm at its *measured* joints.
8. **KEEP = re-send the last command.** Sending the measured opening relaxes
   the squeeze and drops objects (6–10 % per motion, per PyRUA-Lean).
9. **The gripper reading is a rate-limited command, not a measurement**
   (§4.5, inferred). Use the empirical width fit; the URDF finger travel gives
   widths ~25 % too small.
10. **Holding threshold 0.01, not 0.05.** Thin things (coin, key, handle) read
    0.01–0.05.
11. **The finger half-turn is free only when empty.** Holding something,
    flipping roll turns the object 180 deg.
12. **Straight down is a gimbal case.** yaw and roll are the same rotation
    there. Report roll = 0 and put the heading in yaw, or angles jump.
13. **Line paths: seed each waypoint from the previous one** and refuse jumps
    > 0.6 rad (wrist flip). Fall back to a joint swing only away from objects,
    after a joint-space table check.
14. **Accept near misses (≤ 2 cm, ≤ 8 deg)** and say so. Most refusals were
    near misses (11 of 17, per PyRUA-Lean). On real misses, suggest a
    reachable pose (less pitch, or ±z), so the LLM doesn't repeat the same
    target.
15. **A position-only move must keep the current orientation** (unspecified
    angles = current values). Otherwise the wrist turns on every move.
16. **home: lift first, then swing, and allow ~25 actions.** The swing plans
    no path; half the returns took more than 10 actions (per PyRUA-Lean).
17. **The episode can end mid-motion** (RoboDojo stops the moment the task
    succeeds, or the budget runs out). Every loop must check `done` / `spent`.
18. **Docstrings lag the code** in two places: waypoint spacing (2.5 cm in the
    docs vs 2 cm in the code) and `home`'s gripper (measured vs keep). Trust
    the code.
19. **cuRobo's table in RoboDojo sits 2.5 cm below the real top** (z 0.74 vs
    0.765). If we ever use the `ee` path, don't rely on it to keep the
    fingers out of the table. Read from code, not verified in sim.

### 8.4 Open items to verify once assets / simulator are available

- `Assets/Robots/x5/robot_config.yml`: `ee_link` (link6?), `gripper_bias`
  (0.145?), `gripper_scale` ((-0.01, 0.044)?), `gripper_move.sign` and
  `mimic`.
- `Assets/Robots/x5/curobo.yml`: `tool_frames`, `frame_bias`.
- Real joint limits (USD), and whether PyRUA-Lean's measured ones hold.
- The gripper reading = rate-limited command hypothesis (§4.5), and the
  squeeze force (constant ~25 N vs growing with blockage).
- Behaviour of the `ee` action path near IK branch boundaries (the "swing").
