# How robot-use-agent is built

A guide to the parts, in the order you'd need them to understand the whole.
For the plain-language version (with the baseline, the repos and Apple's AMP1),
see [walkthrough.md](walkthrough.md).
Written 2026-11-20. Code references are clickable paths.

## The one-paragraph version

A language model (GPT-6 Astra) gets the task in words, three camera pictures, and
the documentation of a Python object called `robo`. It answers by writing Python
code, which we run. The code calls things like `robo.locate("red block")` (where is
it, in 3D?) and `robo.move_to([x, y, z], pitch=90)` (put the gripper there, pointing
down). Inside `move_to`, inverse kinematics turns the pose into joint angles, and
those go to RoboDojo's simulator as a series of small joint-angle commands. The
model reads what its code printed, writes the next cell, and so on until it calls
`finish`. This is PyRUA-Lean's design, rebuilt lean.

## The big picture: who runs where

RoboDojo evaluates a policy with two separate processes that talk over a websocket:

```
 ┌──────────── simulator process (conda env "RoboDojo") ─────────────┐
 │ Isaac Sim + the task + its success check                          │
 │ our deploy.py: the loop  obs → ask for action → execute → repeat  │
 └───────────────────────────────┬───────────────────────────────────┘
                                 │ websocket (update_obs / get_action / trial_end)
 ┌───────────────────────────────┴───────────────────────────────────┐
 │ policy process (our env): XPolicyLab server + our model.py        │
 │   Bridge  ◄──────►  episode thread:                               │
 │                       agent loop ── LLM (Azure, GPT-6 Astra)      │
 │                       sandbox running the model's cells           │
 │                       robo: kinematics (IK) + perception (SAM3)   │
 └───────────────────────────────────────────────────────────────────┘
```

Why two processes? The benchmark has to stay as published (otherwise our numbers
can't be compared with anyone's). So everything ours lives on the policy side,
and the simulator side only runs a small `deploy.py` that XPolicyLab asks every
policy to provide. A nice side effect: the model's code physically can't touch the
simulator (no handle to cheat with), it only sees what the protocol carries.

---

## 1. The agent loop: one tool, many steps per call

**Before:** the obvious way to drive a robot with an LLM is tool calling with
small tools: `move(x, y, z)` → result + pictures → `close_gripper()` → ... Every
small step is a full LLM call that re-sends the whole history and three images.

**Where it breaks:** a pick-and-place takes dozens of calls, most input tokens
are pictures the model didn't need, and errors pile up.

**So:** give the model ONE tool, `python(code)`, over a persistent session that
holds `robo`. One cell can locate an object, move above it, grasp, check
`holding`, and retry, with no LLM call in between. The model gets back only what
the code printed, and sees a camera only when its code calls `robo.show(...)`.
PyRUA-Lean measured 49% fewer calls and 65% fewer input tokens than tool calling,
and higher success.

- [src/robot_use_agent/agent/loop.py](../src/robot_use_agent/agent/loop.py): the loop.
  Settings from PyRUA-Lean's deploy.yml: 100 cells, 5400 s, 20 "nudges" (text-only
  replies tolerated), images on demand.
- [src/robot_use_agent/agent/sandbox.py](../src/robot_use_agent/agent/sandbox.py): where
  cells run. Same namespace across cells, a fixed set of imports, no files. Errors
  come back as text with only the cell's own lines (library internals are noise).
- [src/robot_use_agent/agent/prompt.py](../src/robot_use_agent/agent/prompt.py): the
  prompt = contract + API reference + knowledge + task card. The API reference is
  **generated from the robot class's docstrings**, so it can't drift from the code.
  Rule that follows: anything the model must not see starts with `_`.
- [src/robot_use_agent/agent/knowledge/robodojo.md](../src/robot_use_agent/agent/knowledge/robodojo.md):
  what the model is told about frames, reach, the gripper, perception, and how
  RoboDojo judges an episode. Adapted from PyRUA-Lean's (no task recipes).

## 2. The LLM client, and a surprise from Azure

[src/robot_use_agent/llm/client.py](../src/robot_use_agent/llm/client.py) retries
when the endpoint is busy, counts tokens, and speaks two APIs.

**The surprise:** PyRUA-Lean called GPT-6 Astra through the Chat Completions API
with tools and `reasoning_effort: high`. Azure refuses that exact combination
for gpt-6-astra (`400: Function tools with reasoning_effort are not supported ...
use /v1/responses`). Turning reasoning off would be a much weaker planner. So the
client translates the same history into the **Responses API** on every call. Like
PyRUA-Lean, the model's private reasoning isn't sent back; each request carries
the visible conversation only. Verified working on 2026-11-20.

## 3. The `robo` object: task space in, joint angles out

[src/robot_use_agent/benchmarks/robodojo/robot.py](../src/robot_use_agent/benchmarks/robodojo/robot.py)

What the model calls: `move_to`, `set_gripper`, `home`, `locate`, `segment`,
`back_project`, `state`, `image`, `show`. Two design rules from PyRUA-Lean:

- **Results, not exceptions.** `move_to` returns a `Move` with `reached`,
  `blocked`, `ik_error` (and reachable alternatives). "Didn't get there" is
  information the code can act on (`if not m.reached: ...`), not a crash.
- **Positions are the grasp point** (the middle of the finger pads, 14.5 cm in
  front of the wrist link RoboDojo reports). Orientation is three angles the model
  can reason about: pitch (0 level, 90 pointing down), yaw, roll.

Things learned the hard way by PyRUA-Lean, kept here:

- One RoboDojo action moves a joint at most ~0.2 rad (5 rad/s × 40 ms), and the
  simulator doesn't wait for the arm to arrive. So motions are split into steps of
  ≤ 0.15 rad: an arm that then lags behind is one that something blocked.
- Every action must carry BOTH arms and BOTH grippers (RoboDojo crashes otherwise);
  the idle arm is held at its measured joints.
- "Keep the gripper as it is" means re-sending the last command, not the measured
  opening: sending the opening relaxes the squeeze and objects slip (6-10% per motion).
- Most tasks only count as solved with both arms back home and grippers open.

## 4. Kinematics: from "where the gripper should be" to joint angles

[src/robot_use_agent/kinematics/arx_x5.py](../src/robot_use_agent/kinematics/arx_x5.py)

**Forward kinematics** (joints → gripper pose) is easy: walk the chain of six
joints from the URDF. Ours reproduces poses the simulator reported to < 1 mm
(tests use 8 logged poses).

**Inverse kinematics** (gripper pose → joints) has no formula. The standard
numerical way: from the current joints, ask "how does the gripper move if I nudge
each joint?" (the Jacobian), solve for the nudge that best reduces the error,
step, repeat. "Damped" least squares adds a penalty on big steps so it stays calm
near singular poses. We try several starting points and keep the solution closest
to the current joints (big shoulder moves cost more).

**Why not use RoboDojo's own IK?** RoboDojo accepts end-effector poses directly
and solves them with cuRobo (this answers one of our open questions). But it solves
each pose from 32 random seeds with no continuity with the current joints, so the
arm can swing wildly, and a failed solve silently costs an action. Doing it
ourselves, seeded from the current joints, keeps motions smooth and predictable.

**Straight lines:** near objects the gripper must move in a straight line, so we
cut the path into 2 cm / 8° waypoints, each solved from the previous one (so the
arm can't jump to another IK branch midway). One thing we found: from the start
pose, the arm is folded at the edge of its reach, and even a 2 cm level move
forward has no solution (10 cm does). That's why `path="auto"` falls back to a
joint swing.

## 5. Perception: 3D from colour cameras, without depth

[src/robot_use_agent/perception/](../src/robot_use_agent/perception/)

**The problem:** RoboDojo's default observation has no depth image and no camera
matrices. Yet the robot needs object positions to the millimetre.

**Step 1, every pixel is a known ray** ([camera.py](../src/robot_use_agent/perception/camera.py)).
The head camera is fixed, so its pose is a constant from RoboDojo's config. Each
wrist camera is bolted to its arm's wrist link, whose pose IS in the observation,
so its pose is `wrist pose × mount`. Verified against simulator values to 0.2 mm.

**Step 2, one camera can't tell height** ([locate.py](../src/robot_use_agent/perception/locate.py)).
SAM3 gives the object's mask; following the mask's rays down to the table gives
its "shadow". But a short object near the camera and a tall one further away cast
the same shadow.

**Step 3, guess heights and let a second camera vote.** Assume the object stands
upright, try every height in 2 mm steps, and for each guess predict what ANOTHER
camera should see. The height whose prediction best matches that camera's mask
wins. With one camera only, take the tallest shape that still explains the mask:
right for boxes, wrong for bowls. That's why the knowledge text tells the model to
move a gripper 9 cm above the object and `locate` again (the wrist camera then
looks down on it).

On synthetic boxes (exact masks): with two cameras, centre within ~2 mm and height
within ~2 mm; with one camera, good on boxes but up to ~2 cm off on a tall rotated
one. SAM3 itself: [sam3.py](../src/robot_use_agent/perception/sam3.py), not yet run
(needs the gated checkpoint).

## 6. The bridge: a model that thinks for minutes vs. a simulator that asks every second

[src/robot_use_agent/benchmarks/robodojo/bridge.py](../src/robot_use_agent/benchmarks/robodojo/bridge.py)

**The problem:** RoboDojo's client loop asks for an action with a fixed 120 s
timeout. Our policy may think for minutes, then needs ~20 actions in a row, each
followed by a fresh observation.

**The fix:** the episode runs in its own thread. When `move_to` sends an action,
it waits for the observation after it. When the client asks and nothing is ready
(the model is thinking), the bridge answers "wait" within 20 s and the client asks
again. Since physics only advances when an action is executed, **the world is
frozen while the model thinks**. When the episode is done, the bridge answers with
an empty list and the client ends the episode.

- [episode.py](../src/robot_use_agent/benchmarks/robodojo/episode.py): one episode
  (prompt, loop, 5 still actions at the end so a multi-stage task's last stage can
  register: RoboDojo checks one stage per action, and ending early is a failure).
- [adapters/xpolicylab/RobotUseAgent/](../adapters/xpolicylab/RobotUseAgent/): the
  XPolicyLab policy folder (`model.py` server side, `deploy.py` client side,
  `deploy.yml` settings). It's symlinked into RoboDojo's XPolicyLab by
  `scripts/link-adapter.sh`, so the benchmark checkout stays untouched.

---

## Where we differ from PyRUA-Lean (on purpose, for now)

The baseline should follow the paper closely, so every difference is a suspect if
our numbers come out lower:

| Area | PyRUA-Lean | Ours | Expected effect |
|---|---|---|---|
| LLM API | Chat Completions + reasoning | Responses API + reasoning (Azure forces it) | probably none; not verified |
| Perception: shapes | upright "prism" and hanging "hang" (bowls) | prism only | worse on bowls, cups |
| Perception: other cameras | same text + point prompts at projected seeds, robot pixels masked as unknown | same text only | fewer second views in clutter, more 1-view guesses |
| Perception: memory | remembers good heights per prompt | none | more height guesses after the arm hides things |
| Perception: round objects | completes the hidden back half of cans | none | 6-14 mm centre bias on cans/bottles (their number) |
| `back_project` | measures the object under the pixel | table plane only | the model must use `locate` for objects |
| API extras | `display()`, `log()`, `camera_meta()`, workspace files | none | small |
| End of episode | ends right after `finish` | 5 still actions, then ends | may help multi-stage tasks |

---

## Tests

`.venv/bin/python -m pytest -q` (63 tests, ~25 s, no simulator, no network):
sandbox, loop (scripted model), camera model, 3D location (synthetic boxes),
kinematics (simulator-logged poses, and identical answers to PyRUA-Lean's own code), robo API and bridge (kinematic fake simulator).

`.venv/bin/python scripts/smoke_fake_episode.py`: the whole adapter path with the
REAL model and the fake simulator (a few LLM calls). Passed on 2026-11-20: the
model wrote one cell that moved, gripped, homed and printed checks, then finished.

Fixed programs instead of the model (`program:` in deploy.yml, or `RUA_PROGRAM`):
cells separated by `# %%`, run in the same sandbox, no LLM calls. For checking the
robot in the real simulator cheaply: `scripts/programs/probe_motion.py`.
