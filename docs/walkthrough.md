# The whole project, from scratch

Written 2026-11-25, from the conversations of 2026-11-20 to 2026-11-25. It
explains the project in the order you'd need it: each section only uses ideas from
the sections before it. For the reference version (every part, with code links),
see [architecture.md](architecture.md); for what's done and next, [status.md](status.md).

---

## 1. The idea: the model writes code

**The obvious way** to drive a robot with a language model is to ask it for joint
angles (the angle of each of the arm's six motors) at every step.

**Where that breaks**, twice:

- The model would have to do the arm's geometry in its head ("which six angles put
  the gripper 3 cm above the block?"). Language models are not built for that.
- Even a simple pick needs a few hundred small commands. One model call per
  command, at seconds to minutes per call, takes hours.

**So we split the work:** the model decides *what* to do, ordinary code handles
*how*. The model writes Python like

```python
robo.move_to([0.10, -0.05, 0.86], arm="right", pitch=90)   # gripper here, pointing down
```

and code we wrote turns that into joint angles and sends them to the simulator.
This is called working in **task space** (you talk about where the gripper should
be) instead of **joint space** (you talk about motor angles).

**The loop:** the model writes a piece of code (a "cell"), we run it, the model
reads what the code printed, writes the next cell, and so on until it calls
`finish`. One cell can do a lot (find an object, move, close the gripper, check it
worked, retry) without asking the model anything in between.

**Where the idea comes from.** Code-as-Policies (2022) had the model write the whole
program *before* the robot moved. The problem: if something goes wrong halfway,
nobody rethinks the plan. Everything we look at here keeps the model **in the
loop**: it writes a little, sees what happened, and adapts.

The code that runs around the model (the loop, the sandbox, the robot library, the
perception, the prompt) is called the **harness**.

## 2. One episode, from the model's side

The model's first message contains:

- a contract: "you have one tool, `python(code)`, and `finish` when done";
- the manual of the `robo` object (generated from our code's docstrings, so it
  can't go out of date);
- a knowledge text: how RoboDojo's frames, reach, gripper and scoring work;
- a task card: the instruction ("put the red block on the blue block"), where each
  gripper starts, how many actions the episode allows;
- three pictures: the head camera and the two wrist cameras.

So **the model looks first**. It sees the blocks in the picture and decides itself
what to call them. After that it sees a picture only when its code asks for one
(`robo.show(...)`): pictures are expensive, and most cells don't need one.

While the model thinks (it can take minutes), the simulator is frozen: physics only
advances when an action is sent. That's what the bridge does
([architecture.md §6](architecture.md)).

## 3. Seeing: `locate` and SAM3

**The problem.** The model knows "pick up the red block", but `move_to` needs a
position in metres. RoboDojo gives only colour pictures: no depth images, no 3D
positions of objects. Who turns "red block" into `[x, y, z]`?

**Step 1: find the pixels.** That's what **SAM3** does (a segmentation model from
Meta): you give it an image and a few words, it returns the outline of the object
(its **mask**: the set of pixels that belong to it) and a confidence score. SAM3 is
the only learned model in the harness besides the LLM itself.

**Step 2: pixels become directions.** We know exactly where the head camera is
(RoboDojo's config) and how its lens works, so every pixel is a known direction in
the room. Each wrist camera is bolted to its arm, and the arm's pose is in every
observation, so we know where those cameras are too.

**Step 3: but one camera can't tell the height.** Following the mask's directions
down to the table gives the object's "shadow". A flat, long object and a tall,
short one can cast exactly the same shadow:

![One camera can't tell height; a second camera decides](images/locate-height-guess.svg)

**Step 4: guess and check with a second camera.** SAM3 also looks for "red block"
in the wrist cameras' pictures. Then: "suppose the block is 2 mm tall" → together
with the head camera's outline, that fixes a 3D shape on the table → predict what
the wrist camera should see → compare with SAM3's outline there. Repeat for 4 mm,
6 mm... up to 36 cm. The height whose prediction matches best wins.

**Step 5: the answer.** `locate` returns the centre `[x, y, z]`, the top's height,
the footprint's length and width, and `grasp_yaw`: how to turn the fingers so they
close across the narrow side.

**With only one camera** there's no second opinion: `locate` takes the tallest shape
that still fits the outline. Right for boxes, wrong for bowls. That's why the
knowledge text tells the model to hover 9 cm above an object and `locate` again:
from there the wrist camera looks straight down on it.

**A worked example** ("put the red block on the blue block"):

```python
b = robo.locate("red block")      # head camera + the wrist cameras that see it too
print(b.center_xyz, b.top_z, b.height_m, b.views, b.note)
```

prints the centre, the top, the measured height, how many cameras agreed, and a
note when something is doubtful ("one view only", "rough match").

Our `locate` is a leaner version of PyRUA-Lean's: theirs also handles bowls hanging
from their rim, remembers heights, and completes the hidden back of round objects.
The full list of differences is in [architecture.md](architecture.md).

**Status:** SAM3 is part of the paper's baseline, so we include it. It hasn't run
here yet: its checkpoint needs a licence only Lucas can accept, and SAM3 plus Isaac
Sim may not fit together in this GPU's 12 GB (not measured yet).

## 4. Moving: `move_to` and inverse kinematics

**Forward kinematics** (joint angles → where the gripper is) is the easy direction:
take the arm's blueprint (its URDF file: six joints and the lengths between them)
and chain the pieces. Ours matches the poses the simulator reported to under 1 mm.

**Inverse kinematics (IK)** is the reverse (where the gripper should be → joint
angles), and there's no formula. So it searches: from the current angles, ask "if I
nudge each joint, how does the gripper move?", take the nudge that best reduces the
error, repeat. ("Damped least squares" is this method with a brake on big steps, so
it stays calm near awkward poses.) We try several starting points and keep the
answer closest to where the arm already is: big shoulder moves cost more.

Two more things `move_to` handles:

- **Straight lines near objects.** The path is cut into 2 cm / 8° pieces, each
  solved from the previous one, so the arm can't flip to a different posture midway.
- **Small steps.** One RoboDojo action moves a joint at most ~0.2 rad, and the
  simulator doesn't wait for the arm to arrive. So motions go out in steps of
  ≤ 0.15 rad: an arm that then lags behind is one that something blocked.

**Which IK do we use?** Our own, in plain numpy:
[`kinematics/arx_x5.py`](../src/robot_use_agent/kinematics/arx_x5.py). PyRUA-Lean
did the same.

**Why not an existing one?** The main reason is to copy the paper: a different IK
would be one more suspect if our numbers came out lower. The method is textbook
(the core is ~60 lines); the harder parts are around it (choosing the closest
posture, straight lines, joint limits, the table), and libraries do those too.
Pinocchio or TRAC-IK would work. Even cuRobo (NVIDIA's, which RoboDojo already has)
could: the problem is *how RoboDojo calls it*, from 32 random starting points that
ignore the arm's current posture, so nearby targets can give wildly different arm
poses. Calling it ourselves from the current posture might be fine; not tried.

**Is ours the same as theirs?** Now, exactly. On 2026-11-25 we ran both on the same
200 random targets. Same method and numbers, but two slips from rewriting:

1. ours pushed the starting angles inside the joint limits before searching, theirs
   doesn't (answers a fraction of a millimetre apart in half the cases);
2. ours forgot a 3 cm margin past the table's edge in the fingertip check (once in
   200, ours accepted a pose theirs refuses).

Both fixed (plus a detail in how rotations near 180° are computed). Now identical in
200 of 200, and [`tests/test_matches_pyrua.py`](../tests/test_matches_pyrua.py)
keeps it that way.

## 5. A pick, written by the model

There is **no `pick` function**, neither in PyRUA-Lean nor in ours. The library
gives three building blocks, and the model composes them, following a recipe from
the knowledge text:

```python
b = robo.locate("red block")
x, y = b.center_xyz[0], b.center_xyz[1]
robo.set_gripper("right", robo.OPEN)
robo.move_to([x, y, b.top_z + 0.09], arm="right", pitch=90)          # hover 9 cm above, pointing down
b = robo.locate("red block", camera="cam_right_wrist")               # look again, from right above
x, y = b.center_xyz[0], b.center_xyz[1]
robo.move_to([x, y, b.top_z + 0.09], arm="right", pitch=90, yaw=b.grasp_yaw)   # turn the fingers
robo.move_to([x, y, b.top_z - 0.018], arm="right", pitch=90, yaw=b.grasp_yaw, path="line")  # down
g = robo.set_gripper("right", robo.CLOSE)
robo.move_to([x, y, b.top_z + 0.10], arm="right", path="line")       # lift
print(g.holding, g.width_m)                                          # got it? how wide?
```

`move_to`'s arguments are always the same few: **where** (`[x, y, z]`, metres, the
point between the finger pads), **which arm**, **orientation** (`pitch` 90 = pointing
down, 0 = level; `yaw` turns the fingers; `roll` twists them), the **gripper** to
hold during the move, and **how** (`path="line"` for straight lines near objects).
It returns a result instead of raising errors: `reached`, `blocked`, and, when the
target is out of reach, reachable alternatives.

Real picks grow long. In PyRUA-RSI's hand-written program for stacking blocks
(section 6), `pick` is ~80 lines: tilted grasps when straight down is out of reach,
retries, a check that the measured width matches a block.

## 6. The baseline: PyRUA-Lean

**What it is.** PyRUA-Lean (arXiv 2610.01939, code at
github.com/DAGroup-PKU/PyRUA-Lean) is exactly the design above: the model writes
cells against a `robo` library with `move_to`, `set_gripper`, `locate` (SAM3), and
the three colour images. Its RoboDojo adapter is public, settings included.

**What GPT-6 Astra does in it:** only the planning. It reads the task, looks at the
pictures, writes every cell. Everything else is fixed code: motion, gripper logic,
IK, and SAM3 for seeing. No robot-trained network (no "VLA", the kind of model that
outputs motions directly).

**Its numbers on RoboDojo:** 51.6% in their own run, 50.4% when RoboDojo's team ran
it. The same model sending poses directly, without code: 22.5%.

**The revealing number:** PyRUA-RSI, the same `robo` library but with one
hand-written program per task and no model at all, gets 82.8% (80.7% on scenes it
wasn't developed on). So the tools aren't the limit: about 30 points are lost
because the model writes the code on the spot. That's where improvement can come
from.

## 7. Why we rewrote it instead of copying it

For the **baseline number**, rewriting doesn't help. That's why the plan has two
tracks ([decision 0001](decisions/0001-reference-run-and-own-implementation.md)):

- **Track A, the replication:** run PyRUA-Lean's own adapter, unchanged.
- **Track B, our own implementation:** for improving on it afterwards. Their repo
  is ~24,000 lines over five benchmarks (~5,000 for RoboDojo); ours is ~2,500 and
  we know every line. And in a learning project, writing it is understanding it.

The cost is what the IK check showed: a rewrite brings its own bugs, so every part
must be checked against theirs. Honestly, copying their files and trimming them
would have been the safer path to the same place; we can still switch part by part
(their licence allows it with credit, which [NOTICE](../NOTICE) gives).

## 8. The repos we use

```
robot-use-agent/          ← ours: the only one we edit
└── third_party/          ← other people's code, cloned as published, never edited
    ├── robodojo/         ← the benchmark: scenes, tasks and the judge
    │   ├── XPolicyLab/   ← the standard "plug" that policies connect through
    │   └── third_party/
    │       ├── IsaacLab/ ← robotics tools built on top of Isaac Sim
    │       └── curobo/   ← NVIDIA's IK solver (RoboDojo uses it for pose commands; we don't)
    ├── pyrua-lean/       ← the paper's code: our reference
    └── xpolicylab/       ← a spare copy cloned early to read; not needed
```

**Isaac Sim** (the engine that simulates physics and renders the camera images) is
not a repo: it's a pip package of several GB, installed into the `RoboDojo` conda
environment (install finished 2026-11-25).

**How they fit:** any policy that provides two XPolicyLab files (`model.py`,
`deploy.py`) can be evaluated by RoboDojo. Ours live in `adapters/`; a symlink (a
shortcut that points to another folder) makes them appear inside RoboDojo's
XPolicyLab, so we never touch RoboDojo's files.

**One catch:** PyRUA-Lean's submission ran against RoboDojo commit `cb2a37d`
(2026-10-08, their `SUBMISSION.md`); our clone is today's `main` (`c3af1ac`). How
much changed in between isn't checked. If our numbers differ, that's a suspect.

## 9. Apple's AMP1: the same idea, a different philosophy

Paper: "On Agentic Manipulation Policies" (Apple, arXiv 2611.09892). Code:
github.com/apple-aiml-research/ml-amp (includes RoboDojo). Detailed notes:
[research/amp1-agentic-manipulation-policies.md](research/amp1-agentic-manipulation-policies.md).

**Same core as PyRUA-Lean.** The model writes Python in a persistent session,
reads what it printed, sees pictures only when its code shows them, and works in
task space (the harness does the IK, also damped least squares). They call this an
**agentic manipulation policy** (AMP); AMP1 is their harness.

**The difference is the philosophy of the harness.** PyRUA-Lean gives the model a
*few smart tools*; AMP1 gives it *many raw tools* and lets it build the rest:

1. **Seeing.** PyRUA-Lean: ask by name, `locate("red block")`, get a 3D answer.
   AMP1: the harness builds a 3D map of the table from depth cameras; every object
   is a blob with an ID, tracked over time ("red object, 5 cm"). The model decides
   which one is the block, and fixes the map when it's wrong.
2. **Moving.** PyRUA-Lean: one target at a time, `move_to(pose)`; the library
   chooses the path, notices a blocked arm, suggests alternatives. AMP1: the model
   writes the whole route (poses with arrival times and gripper commands); the
   harness checks it (reachable? too fast?) and runs it.
3. **Help.** PyRUA-Lean has RoboDojo lessons built in (gripper tricks, going home,
   scoring notes). AMP1 deliberately has no grasp, place or push helpers. Their
   finding: such helpers *hurt* strong models, because they hide failures the
   model would otherwise see and fix; they help weak models.
4. **Memory.** PyRUA-Lean: every episode from zero. Plain AMP1 too: the model writes
   its grasp and place functions anew each episode and they're thrown away. The
   variant **AMP1+** keeps a folder of notes and code across episodes.

**What it doesn't leave to the model.** AMP1 is not "discover everything": the
harness still provides the infrastructure. IK and trajectory execution with safety
checks, a perception map, renders, collision checks, and (on most benchmarks)
depth and exact camera positions. What it leaves out are *manipulation decisions*:
where to grasp, how to place, when to push.

**How AMP1+ learns without retraining.** The problem: every episode starts from
zero, so the model rediscovers the same things every time, and never learns rules
the instructions don't state. The fix: practice. The agent plays a task on 4
layouts at a time and is told only pass or fail. After each round, one copy reads
all the transcripts and writes notes and code into the memory folder; the next
round reads it. Up to 12 rounds (48 episodes). The model's weights never change.
Example (Mahjong): comparing a failed and a successful episode, it noticed the
tile had to stand the right way up, which the instruction never said.

**Their other findings**, on RoboLab-120 (another Isaac Sim benchmark, one arm):

- **The model matters most.** Same harness: Opus 5.5 82.8%, Haiku 5.5 51.6%,
  Opus 4.5 35.2%. More reasoning helped every model.
- **But a bad harness can waste a good model.** With the same model (Opus 5.5),
  AMP1 got 84.7% on a 30-task subset where Astranomy (one small step per model
  call, no code) got 25.3%.
- **Strong models rebuild missing senses.** Without depth images the model
  triangulates points across cameras itself; without camera positions it
  calibrates the camera itself (taking pictures at known gripper poses). Success
  barely drops (82.8% → 75.8%), but it needs more calls (35 → 54). Weak models
  collapse instead (Haiku: 51.6% → 10.7%).
- **Pictures beat text.** Replacing images with text descriptions of them dropped
  Opus 5.5 from 75.8% to 36.8%.
- **Cost:** about USD 1.39 per RoboLab episode with Opus 5.5.

**How the approaches line up** (on RoboDojo, the one benchmark we share; the
question is how much the system knows before the episode starts):

| System | Writes code during the episode? | Prepared before the episode | RoboDojo |
|---|---|---|---|
| GPT-6 Astra sending poses directly | no | nothing | 22.5% |
| AMP1 (Opus 5.5) | yes | a general harness; on RoboDojo, pictures only (no depth, no camera positions) | 26.4% |
| **PyRUA-Lean** (GPT-6 Astra) | yes | a library made for RoboDojo: camera positions, SAM3, IK, gripper tricks | 50.4–51.6% |
| AMP1+ (Opus 5.5) | yes | AMP1, plus notes and code from practising each task | 84.1% |
| PyRUA-RSI | no model | one ready-made program per task | 82.8% |

Robot knowledge (PyRUA-Lean) roughly doubles the zero-shot score; task knowledge
(practised or written in advance) gets to ~83%. Our guess for AMP1's low zero-shot
number (not verified): on RoboDojo it starts without depth or camera positions, and
must work them out every episode.

**What it means for us.** A natural step after the baseline: AMP-style practice and
memory on top of PyRUA-Lean's harness, starting from ~50% with the robot knowledge
already built in, instead of AMP1's 26%. Whether that adds up isn't tested. The
catch is cost: AMP1+'s practice is up to 48 episodes per task, and they ran it 5
times per task.

---

## Glossary

- **Task space / joint space:** talking about where the gripper should be / about
  motor angles.
- **IK (inverse kinematics):** gripper pose → joint angles. **FK:** the reverse.
- **Harness:** everything around the model: loop, sandbox, robot library,
  perception, prompt.
- **Mask:** the set of pixels that belong to one object in an image.
- **SAM3:** Meta's model that returns the mask of an object named in words.
- **VLA (vision-language-action model):** a network trained on robot data to output
  motions directly. **WAM:** world-action model, a similar trained policy.
- **Zero-shot:** solving a task on the first try, with no practice or examples.
- **Agentic manipulation policy (AMP):** Apple's name for "a general model in the
  loop, commanding the robot through code".
