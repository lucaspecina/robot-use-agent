# PyRUA-Lean agent loop on RoboDojo (XPolicyLab path)

Research notes from reading the reference code (2026-11-20). Configuration
covered: runtime `openai`, arm `cells`, robot `robodojo_xpl_rgb`, primitives
`no-vla`, images `on-demand`, feedback `pure`. This is what
`integrations/xpolicylab/PyRUA_Lean/deploy.yml` runs.

How to read this:

- Every path is relative to `third_party/pyrua-lean/` unless stated otherwise.
  `file:line` points at the code as checked out.
- "Code says" means the reference code does it (read, not run). **Not
  verified** means it was not checked against RoboDojo, XPolicyLab, the paper,
  or a real run.
- Claims about how RoboDojo behaves (how it judges episodes, when it ends one)
  are PyRUA-Lean's claims, from its comments and knowledge text. None were
  checked against RoboDojo's code. They are marked "per PyRUA-Lean".
- The rendered prompt quoted below was produced offline with a scratch script
  that calls the reference library's own `arm_contract` / `api_reference` /
  `knowledge_text` / `TaskCard.render`, using placeholder card values. No
  simulator, no LLM.

---

## 0. The whole picture in one screen

```
XPolicyLab eval client (owns Isaac Sim)          policy server (this repo's job)
  deploy.py: eval_one_episode                      model.py: Model -> Bridge
    update_obs(obs) ---------------------------->  first obs starts thread: play_episode(...)
    get_action() <-- WAIT every poll_s=20 s ----   run_openai_agent(prompt, 3 card PNGs, ArmToolkit)
                 <-- one native joint action ---     LLM -> tool_calls[python(code)] -> exec cell
                                                     cell calls robo.move_to(...) -> IK -> Bridge.step()
    get_action() <-- [] (program finished) -----   finish / budget / nudges exhausted
    _judge_as_it_stands(); trial_end(verdict) ->   verdict stored in result.json (model never sees it)
```

- One episode = one chat conversation. There is **no system message**. The
  first `user` message holds the whole prompt plus the 3 step-0 camera images.
- Tools: `python(code)` and `finish(status, summary)`. Each tool call gets a
  `tool` message: a JSON string of what the cell produced. Images asked for
  with `robo.show(...)` come after it in one extra `user` message.
- Budgets: at most 100 `python` cells. 5400 s wall clock is only a safety
  ceiling, and the prompt does not mention it. The simulator's own
  native-action budget also applies.
- No context management: the full history, every image included, is re-sent
  on every request.

---

## 1. Prompt structure

### 1.1 Messages

| # | Role | Content | Where |
|---|---|---|---|
| 1 | `user` | `[{"type":"text","text": <prompt>}, image_url(cam_head.png), image_url(cam_left_wrist.png), image_url(cam_right_wrist.png)]` | `src/pyrualean/openai_runtime.py:339-354` |
| 2 | `assistant` | model reply (`content`, `tool_calls`) | `openai_runtime.py:490-499` |
| 3 | `tool` | one per tool call: `{"role":"tool","tool_call_id":id,"content":<JSON text>}` | `openai_runtime.py:554-556` |
| 4 | `user` (optional) | the images those tool calls asked for, plus a text note | `openai_runtime.py:579-586` |
| ... | `user` (nudge) | `NUDGE_TEXT` when the model replied without a tool call | `openai_runtime.py:526` |

- No system message: the transcript starts with a `user` message
  (`openai_runtime.py:354`). The `PromptBundle` system/user split in
  `prompt.py:377-392` is used only by the single-shot `generate` path, not by
  the cells arm.
- The prompt is one string with four parts joined by blank lines
  (`src/pyrualean/play.py:119-158`):
  1. the contract (`arms.arm_contract`),
  2. `"# API reference (the `robo` object)\n\n"` + `api_reference(robot_cls, primitives="no-vla")`,
  3. the knowledge text (`knowledge/robodojo_xpl_rgb-novla.md`),
  4. the task card (`TaskCard.render()`).
- Images are PNG as base64 data URIs: `data:image/png;base64,...`, with no
  `detail` field (`openai_runtime.py:105-111`). They go at native resolution:
  RoboDojo cameras are 640x480 (`robodojo.py:669`), and `image_max_side`
  defaults to 0 = no downscale (`play.py:992-996`, `openai_runtime.py:85-102`).
  If you set a downscale, a note telling the model the scale factor is
  appended to the prompt (`openai_runtime.py:346-353`). What the provider does
  with no `detail` field: not verified.
- Each episode writes the prompt to `prompt.txt` (`play.py:634`), and
  `result.json` records its length and SHA-256 (`play.py:635-639`).
- Size: the rendered prompt is about **45,250 characters** (contract 2.6k, API
  reference 22.5k, knowledge 19.3k, card 0.8k). That is roughly 11k text
  tokens at ~4 chars/token, plus the 3 images (not measured).

### 1.2 Contract text (rendered for this configuration)

Template: `CELLS_CONTRACT`, `src/pyrualean/arms.py:507-533`. It is filled with:

- the image note for `on-demand` (`arms.py:574-582`),
- the feedback note for `pure` (`arms.py:589-594`),
- the "final" scoring bullets, because the robot has no `done` (`arms.py:638-646`),
- the "calls" ending note, because `max_turns` is set (`arms.py:674-686`; `play.py:630` passes `budget_mode="calls" if max_turns else "wall"`),
- the robot wording from the adapter (`arms.py:751-769`, `robodojo_xpl_rgb.py:304-317`).

Verbatim output (the two long lines are long in the original too):

```text
# How you control the robot

You control a dual-arm ARX-X5 robot in the RoboDojo benchmark through ONE tool,
`python(code)`.  Each call executes your code in a persistent Python session
(like a notebook): `robo` (a `RobodojoOfficialColourRobot` bound to the live simulator, a
SAM3 segmentation service), `np`, `math`, `time`,
`log(value)` and `display(image)` are predefined, and every variable,
function or import you create stays
available in later calls: helpers you define once can be called directly in
any later call, without re-defining or re-importing them.  The tool returns exactly what your code produced: stdout, stderr, the exception if any, and the value of a trailing expression.  Nothing else is added: print what you want to know (for example `print(robo.state())` or the result of a motion call).
Images are NOT attached automatically: call `robo.show('cam_head')`, `robo.show('cam_left_wrist')` or `robo.show('cam_right_wrist')` to see a current camera view, or `display(image)` to show any image array you built (a crop, an overlay, a picture you kept in memory), when you need to look before writing the next turn.  Prefer cells that carry out several steps with in-code checks (segment, back_project, gripper opening, Move.reached) and look only when a decision depends on the picture.
The session is sandboxed: you may import `numpy`, `math`, `time`, `json`,
`re`, `PIL` and other pure-computation modules, but not `os`, `sys`,
`subprocess`, `pathlib` or networking, and `open` only works inside your
workspace; code that reaches for Python internals (`__globals__`,
`__subclasses__`, ...) is refused.

# How the episode is scored

- Success is judged by the benchmark from the final scene, after the episode
  has ended.  Nothing reports it while you work: no result carries a
  task-success flag, so judge progress from the images and the robot state.
- The number of `python` calls in an episode is limited (every call counts,
  including calls that only look, print or display); the episode also ends
  after <native action budget> simulator steps.  At either limit the scene is judged
  as it is, so make every call do purposeful work and verify results in code.
- When the scene shows that the instruction is satisfied, call
  `finish(status="success", ...)` and stop.  If you cannot make progress, call
  `finish` with `failure` or `stuck`.

Your working directory is a scratch workspace: you may keep notes or helper
files there.  Do not read files outside it and do not use the shell to reach
the simulator; every action goes through `python`.
```

Notes:

- The model is told the cells are limited, but **not how many** (100). This
  is on purpose (`arms.py:727-729`; `docs/guide/running.md:112`).
- The 5400 s wall clock is **not** in the prompt in this mode
  (`play.py:502-504`).
- `<native action budget>` is the task's step limit, which the RoboDojo client
  reports (`hosts/xpolicylab_robodojo.py:468-472`). Per-task values: not
  verified.

### 1.3 How the API reference is generated

`api_reference()` in `src/pyrualean/prompt.py:166-238` renders the live
robot class with `inspect`:

1. **Class docstring** of `RobodojoOfficialColourRobot`
   (`robodojo_xpl_rgb.py:102-147`). It covers frames, grasp point, pitch/yaw/roll,
   gripper sign conventions, the native-action budget, and the cameras.
2. **Constants**: uppercase class attributes that are not `ClassVar`-annotated
   and not on `RobotBase` (`prompt.py:183-201`). Result:
   `robo.ARMS = ('left', 'right')`, `LEFT`, `RIGHT`, `CLOSE = 1`, `OPEN = -1`,
   `KEEP = 0` (`robodojo.py:551-556`).
3. **Public methods and properties** in definition order, base classes first,
   with overrides kept in place (`prompt.py:106-125`). Left out:
   - names starting with `_`,
   - `ledger` / `backend`,
   - `ABSENT_MEMBERS` (`done`, `world_map`; `robodojo.py:573`),
   - `VLA_PRIMITIVES` (`pi0_pick`; `robodojo.py:591`).

   Signature lines are wrapped above 88 chars, and each docstring is indented
   under its signature (`prompt.py:65-85`).
4. **Result types**: every frozen dataclass in `RESULT_TYPES`, with fields,
   docstring and public properties (`prompt.py:88-103, 211-219`). Types that
   only VLA methods return are dropped (`prompt.py:138-154`).
5. **Exceptions** block (`prompt.py:220-233`).
6. Under `no-vla`, the `VLA_REFERENCE_EDITS` string substitutions run, and
   each must match exactly once, or the build fails loudly
   (`prompt.py:157-163, 235-237`; edits at `robodojo.py:593-603`).

Entries the model sees, in order:

- Attributes and state: `robo.task`, `robo.state(step=-1)`, `robo.image(camera='cam_head', *, resolution='high', step=-1)`
- Looking and raw data: `robo.show(camera='cam_head')`, `robo.artifact(name, *, step=-1)`, `robo.camera_meta(camera='cam_head', *, step=-1)`
- Perception: `robo.segment(text_prompt, camera='cam_head', min_score=0.2)`, `robo.back_project(row, col, camera='cam_head')`, `robo.locate(text_prompt, camera='cam_head', min_score=0.2)`
- Motion: `robo.move_to(xyz, arm='right', gripper=0, pitch=None, yaw=None, roll=None, path='auto')`, `robo.set_gripper(arm, gripper, opening=None)`, `robo.home(arm='both')`

Result types: `State`, `ArmState`, `Move`, `Gripper`, `Home`, `ObjectSight`,
`Segment`, `SeenPoint`. The exceptions block, verbatim:

```text
Exceptions:
    ToolError(RuntimeError): a call was rejected or a service failed; catch it if you have a fallback.
    ValueError: an argument was invalid (e.g. a planar move over 0.30 m) - nothing was executed.
    EpisodeFinished(BaseException): the episode is over (reason: truncated | timeout | cancelled); return.
```

(`terminated` is left out of the reasons because the robot has no `done`,
`prompt.py:221-224`. The "planar move over 0.30 m" example comes from LIBERO
and does not fit RoboDojo's `move_to`.)

The design rule (`_robot.py:21-24`, `robodojo.py:38-39`): **docstrings are
the model-facing documentation**. Anything not meant for the model must start
with `_`.

### 1.4 Knowledge text: `knowledge/robodojo_xpl_rgb-novla.md` (289 lines)

Loaded by `knowledge_text("robodojo_xpl_rgb", "no-vla")`, which reads
`knowledge/<name>-novla.md` (`prompt.py:241-257`). It describes how the tools
behave and holds no task recipes (`integrations/xpolicylab/PyRUA_Lean/README.md:81`).
Sections and key facts:

**Frames, units, robot** (lines 3-12)
- x runs across the table (left arm at negative x, on the left of the head
  image), y points away from the robot, z is up. Metres and degrees.
- Arm bases are at x = ±0.30, y = -0.45. The table top is at z = 0.765.
- `robo.task` is authoritative: obey it verbatim.

**Grasp point and orientation** (14-34)
- `move_to` drives the grasp point, 0.145 m out from the end-effector link.
  The pads span about ±1.2 cm, and the fingertips reach 1.3 cm beyond the
  grasp point, so pointing straight down it cannot go below about 1.5 cm above
  a surface.
- `pitch`: 0 = level, 90 = straight down. `yaw`: 0 = away from the robot,
  +90 = towards the robot's left. `roll` turns the fingers.
- An empty gripper may arrive at `yaw + 180`. An angle you leave out keeps its
  current value.

**Motion** (36-106)
- IK runs in the library. `path="auto"` follows a straight line, about 2 cm
  or 8° per native action, and falls back to swinging the joints.
  `path="line"` is the line or nothing: use it near objects.
- `reached` means within 0.01 m and 5°.
- An unreachable pose moves nothing; `ik_error` names reachable alternatives.
  A miss of up to 2 cm / 8° is accepted.
- A reach table by height and pitch. Pointing straight down, reach shrinks
  with height: at z = 1.0 there is none. Take tall objects from the side.
- To carry something: lift, travel above everything, then descend.
  `blocked` means something is in the way. Move one arm at a time.
- Twist: same point, another roll or yaw (wrist limit about ±178°).
- `home()` takes 5 to more than 10 native actions. Check `reached`.
- A press: close the gripper and `move_to` 1-2 cm below the touch point.
  Count the presses.
- A third arm driven by the benchmark appears in a few tasks. It moves only
  while native actions run.
- Cost of motion: a 10 cm line is about 5 actions; a 40 cm swing with a 90°
  turn is about 15.

**Gripper** (108-152)
- Commands are signed: CLOSE = 1, OPEN = -1, KEEP = 0.
- Measurements are openings: 1 = open, 0 = closed.
- Width = 0.002 + 0.109 × opening. `holding` is reported for objects thicker
  than about 3 mm.
- About 23 N per cm per finger. `holding` does not prove the right object is
  held.
- Carry with CLOSE in every `move_to`.
- Recipes for a top grasp and a side grasp. To put something down: lower it,
  open, lift straight up.

**Perception** (154-241)
- 3 RGB cameras at 640x480, no depth. `cam_head` decides identity.
- `locate` gives centre, top_z, footprint, long axis and grasp_yaw.
  `views >= 2` → 1-3 mm. `views == 1` → the height is a guess.
- Re-locate from above (8-10 cm, `pitch=90`; for tall objects `pitch` 45-60).
  Then readings are good to 1-2 mm.
- An arm hides things from the head camera. The segmenter returns the best
  OTHER match when the target is hidden: watch score < 0.4.
- Height memory per prompt.
- Objects resting on other objects or in the gripper are not measured
  correctly.
- Readings are only valid for the current observation.

**Judging progress** (243-279): what the model is told about how RoboDojo
judges episodes, per PyRUA-Lean. These facts were "read from RoboDojo's task
code" (`integrations/xpolicylab/PyRUA_Lean/README.md:81`); not verified by us.
Verbatim:

```text
- Nothing reports task success while the episode runs: no result carries a
  task-success flag.  Judge progress from the images and the robot state,
  and say so when you cannot tell.
...
- The benchmark checks the final scene strictly: positions to about a
  centimetre and angles to a few degrees of the arrangement asked (a row is
  straight, a stack centred, a part upright); EVERY object the instruction
  names; containers and fixtures where they were and upright; the exact
  number of presses; in a task that asks to push or slide something, lifting
  it can fail the task.  "Nearly" is a failure.  Before finishing, `locate`
  each object again, compare with what is asked, and correct what is off
  while budget remains.
- What else is checked: objects you did not mean to move (things you knock
  over or out of place count against you: reach between close neighbours
  with a narrower opening); plurals ("the wooden blocks" means all of them,
  whatever their colour); articulated parts pushed to the end of their travel
  (a lever most of the way down, a lid shut within a few degrees; a free lid
  swings when touched); liquids: nearly all of it in the target at the moment
  the container comes back upright, and the container upright at the end -
  liquid visible in a cup is not enough.
- Most tasks count as done only once BOTH arms are back at the pose they
  started in (within 0.15 m and 20 degrees) with BOTH grippers open (an
  opening above 0.8, for a few tasks 0.9), the scene being as the instruction
  wants it at that moment - whether or not the instruction says to reset the
  arms.  So release what you hold, `set_gripper(arm, robo.OPEN)` on both arms,
  lift clear and end with `home("both")`.  Keep about 20 native actions for
  it; nothing is lost where a task does not ask for it.
- Finish when the scene shows that the instruction is satisfied and the arms
  are back and open.
```

Related claim in code: "RoboDojo counts 45 of its 54 tasks as solved only
with both arms back" (`robodojo.py:18`). Not verified. Note the mismatch:
54 tasks there against 42 simulation tasks in the docs.

**Safety and recovery** (281-289)
- Inspect after motion. After a failure, change one meaningful variable.
- Never repeat the same recovery.
- There is exactly one episode and no reset.

### 1.5 Task card

Built by `dump_card` (`hosts/xpolicylab_robodojo.py:441-485`) and rendered by
`TaskCard._render_generic` (`prompt.py:340-374`). Template (real values filled
at run time; instruction = the RoboDojo observation's `instruction`):

```text
# Task card
- robot: robodojo_xpl_rgb
- task: <task_name>
- variant: arx_x5
- seed: <layout index>
- task instruction (authoritative): '<instruction from RoboDojo>'
- left arm initial grasp point [x, y, z]: [x, y, z] m
- left gripper initial pitch / yaw / roll: P / Y / R deg
- left gripper opening: 1.00 (1 = open, 0 = closed)
- right arm initial grasp point [x, y, z]: [x, y, z] m
- right gripper initial pitch / yaw / roll: P / Y / R deg
- right gripper opening: 1.00 (1 = open, 0 = closed)
- native action budget: <step_limit> (a motion call spends one or more)
- simulator step budget: <step_limit>
- attached images: cam_head (cam_head.png), cam_left_wrist (cam_left_wrist.png), cam_right_wrist (cam_right_wrist.png). They are step 0 of your run, exactly what `robo.image('cam_head')`, `robo.image('cam_left_wrist')`, `robo.image('cam_right_wrist')` return before any motion.
```

- `seed` here is the **layout index**. The eval seed (0/1/2) only appears in
  the run directory name (`integrations/xpolicylab/PyRUA_Lean/model.py:151-160`).
- The step limit comes from `TASK_ENV.step_lim`, which `deploy.py` reads and
  passes in `additional_info["pyrualean"]` (`integrations/xpolicylab/PyRUA_Lean/deploy.py:42-67`).
- The card holds nothing privileged: no object poses
  (`hosts/xpolicylab_robodojo.py:444-446`).

---

## 2. Tools and tool results

### 2.1 JSON schemas

Defined MCP-style in `arms.py:203-261` and converted to OpenAI `tools` in
`openai_runtime.py:114-127`. The request sends `tools`, `tool_choice: "auto"`
(the default; deploy.yml does not override it) and no `parallel_tool_calls`
field (`openai_runtime.py:398-409`).

```json
[
  {
    "type": "function",
    "function": {
      "name": "python",
      "description": "Execute Python code in a persistent session where `robo` (the robot), `np`, `math` and `time` are defined. Variables, functions and imports persist between calls. Returns stdout, stderr, the exception if any, the value of a trailing expression, the robot state, and the current camera images whenever the robot moved.",
      "parameters": {
        "type": "object",
        "properties": {"code": {"type": "string", "description": "Python source"}},
        "required": ["code"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "finish",
      "description": "End the episode. Call it once the task predicate has fired (a tool result showed terminated=true) or when you cannot make progress, then stop.",
      "parameters": {
        "type": "object",
        "properties": {
          "status": {"type": "string", "enum": ["success", "failure", "stuck"]},
          "summary": {"type": "string", "description": "one or two sentences"}
        },
        "required": ["status", "summary"]
      }
    }
  }
]
```

Both descriptions are **static**: the same text for every images, feedback
and robot setting. In this configuration they contradict the contract:

- The `python` description promises "the robot state, and the current camera
  images whenever the robot moved". Neither is true with `pure` /
  `on-demand`.
- The `finish` description mentions `terminated=true`, which RoboDojo results
  never carry.

This is a quirk of the reference. Whether it affects results: not verified.

### 2.2 What a tool result looks like (feedback = pure)

`ArmToolkit._python` (`arms.py:393-442`) builds a dict. `_feedback` with
`pure` adds nothing except images (`arms.py:331-332`). The `tool` message
content is `json.dumps(result, indent=2)`, cut at **20,000 chars** with
`"\n[truncated]"` (`arms.py:58, 68-73`; `openai_runtime.py:211-214`).

Keys, in insertion order:

| Key | When |
|---|---|
| `cell` | always: the 1-based cell index |
| `value` | trailing expression evaluated to non-None: `repr`, trimmed to 4000 chars |
| `episode_finished` | `EpisodeFinished` escaped the cell: its reason (`truncated`, `timeout`, `cancelled`, `call_budget`) |
| `exception` | a traceback (`traceback.format_exc()`, trimmed to 4000), `"SyntaxError: ..."`, `"SystemExit: ..."` or the sandbox refusal |
| `stdout`, `stderr` | always for code that ran (empty strings included), trimmed to 8000 chars |
| `elapsed_s` | seconds, 2 decimals |
| `images` | names of attached images: `cam_head.png`, ..., `display_0`, ... |
| `display_errors` | `display()` items that could not be turned into a PNG |

Example (pure, one `robo.show('cam_head')`):

```json
{
  "cell": 4,
  "stdout": "Move(arm='right', ..., reached=True, ...)\n",
  "stderr": "",
  "elapsed_s": 6.31,
  "images": ["cam_head.png"]
}
```

Short-circuit cases that return only `{"cell", "exception"[, "images"]}`, with
no stdout and no elapsed:

- **Blocked names** (`arms.py:408-411`). The text is:
  `"SandboxError: __globals__ may not be used by policy code; the cell was not run.  Stay within the documented `robo` API."`
  (`arms.py:125-131`).
- **SyntaxError** (`arms.py:413-417`).

Trimming rule: `_trim(text, limit)` keeps the first and last `limit/2` chars
and puts `"\n... [N chars omitted] ...\n"` between them (`arms.py:108-115`).

Other text-only results:

- Unknown tool: `{"error": "unknown tool: X"}` (`arms.py:276`).
- Arguments that are not valid JSON:
  `{"error": "tool arguments are not valid JSON: ..."}` (`openai_runtime.py:248-259, 543-545`).
- Budget spent:
  `{"error": "call budget exhausted: the episode is over, call finish", "cell": N}`
  (`arms.py:394-400`).
- `finish` → `{"ok": true, "status": ..., "summary": ...}` (`arms.py:305-312`).
  `environment_terminated` is never added because the robot has no `done`
  (`arms.py:310-311, 314-320`).

### 2.3 How images reach the model (images = on-demand)

1. `robo.show(camera)` only queues the camera name (`_robot.py:220-230`).
   `display(img)` queues any array, PIL image or PNG bytes
   (`arms.py:197-199`).
2. After the cell, `_attach_images` maps each queued camera to
   `"<camera>.png"` at the latest recorded step. The robot records a step
   after every motion, grip or home, and at the start. Display items are
   encoded as PNG (`arms.py:355-382`; `_robot.py:130-136`;
   `hosts/robodojo_native.py:94-126, 249-253`).
3. The OpenAI schema has no images in `tool` messages, and a `tool` message
   may not be separated from its `tool_calls`. So all images from **all** tool
   calls of one assistant turn are collected, and **one** `user` message is
   added after the last `tool` message (`openai_runtime.py:529-586`). It looks
   like this:

```json
{"role": "user", "content": [
  {"type": "text", "text": "Images returned by tool call call_abc (cam_head.png); they are not part of the text result."},
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
]}
```

The template, verbatim (`openai_runtime.py:72`):

```text
Images returned by tool call {sources}; they are not part of the text result.
```

`{sources}` is `"<call_id> (<name>, <name>)"`, joined with `"; "` when there
are several calls.

- Encoding: PNG, base64 data URI, native 640x480. No `detail` field.
  Optional downscale with `image_max_side` (not used by deploy.yml).
- The recorded copy (`messages.json`) swaps every image for
  `{"type": "image_ref", "image_ref": "<out>/images/NNN_<name>.png"}`
  (`openai_runtime.py:157-199`).
- A test pins down the message order `user, assistant, tool, user`
  (`tests/test_openai_runtime.py:163-176`).

---

## 3. The loop (`run_openai_agent`, `openai_runtime.py:262-649`)

### 3.1 Configuration actually used

| Setting | Value | Source |
|---|---|---|
| model | `PYRUALEAN_MODEL` (e.g. `gpt-6-astra`), since deploy.yml has `model: null` | `PyRUA_Lean/model.py:166`, `deploy.yml:23` |
| endpoint | `PYRUALEAN_BASE_URL`, else `OPENAI_BASE_URL`; `/chat/completions` is added | `model.py:174`, `play.py:666-669`, `openai_runtime.py:309-311` |
| API key | env var named by `PYRUALEAN_API_KEY_ENV`, else `OPENAI_API_KEY`; sent as Bearer | `model.py:175`, `play.py:687-691`, `openai_runtime.py:133-151` |
| `max_turns` | **100** python cells (`finish` is not counted) | `deploy.yml:24` |
| `budget_s` | **5400** s wall clock (safety ceiling, not in the prompt) | `deploy.yml:25` |
| `max_tokens` | **8192** per reply (CLI default 4096) | `deploy.yml:29`, `play.py:977` |
| `nudges` | **20** (CLI default 2) | `deploy.yml:30`, `play.py:997-1002` |
| `reasoning_effort` | **`"high"`**, via `extra_body`, merged into every request body | `deploy.yml:31-32`, `openai_runtime.py:408-409` |
| `temperature` | not sent (provider default) | `openai_runtime.py:404-405` |
| `tool_choice` | `"auto"` | `openai_runtime.py:277` |
| request timeout | 900 s (`PYRUALEAN_OPENAI_TIMEOUT_S`), capped by the time left | `openai_runtime.py:64, 419` |
| retries | 10 (`PYRUALEAN_OPENAI_RETRIES`) | `openai_runtime.py:57` |
| 429 max pause | 120 s before jitter (`PYRUALEAN_RATE_LIMIT_MAX_WAIT_S`) | `openai_runtime.py:62` |
| `poll_s` / `wrap_up_s` | 20 s / 30 s (XPolicyLab bridge) | `deploy.yml:37, 41` |

`play_episode(reasoning_effort="xhigh")` is the Codex/Claude knob
(`play.py:454`). `model.py` does not pass it, so `result.json` records
`"reasoning_effort": "xhigh"` (`play.py:547`). The request actually carries
`"reasoning_effort": "high"` from `extra_body`. The real value lives in
`generation.options.extra_body`.

### 3.2 Each iteration (`openai_runtime.py:458-600`)

1. Stop if the wall clock is spent (→ `timeout`) or if `should_stop()` is true.
   `should_stop` is `backend.episode_over`, which turns true once the RoboDojo
   client has ended the episode (`play.py:699`;
   `hosts/xpolicylab_bridge.py:244-247`).
2. If the cell budget is spent and `finish` was not called, allow **one** more
   reply (`post_budget_replies = 1`), then stop (`openai_runtime.py:371-373, 465-468`).
3. `chat()`: POST `{model, messages, tools, tool_choice, [temperature], [max_tokens], **extra_body}`.
4. Usage: `prompt_tokens`, `completion_tokens`, `prompt_tokens_details.cached_tokens`
   and `completion_tokens_details.reasoning_tokens` are summed
   (`openai_runtime.py:202-208, 478-481`).
5. The assistant message is appended. `content` becomes `""` when there are
   no tool calls and the content is not a string; providers reject `null`
   (`openai_runtime.py:486-493`). `reasoning_content` / `reasoning` is
   **recorded but not sent back** (`openai_runtime.py:496-499`; test at
   `tests/test_openai_runtime.py:168`).
6. **No tool call**:
   - If the episode is "done" (finish recorded, or `_reported_success()` = the
     client's verdict is success, or the budget is spent), stop
     (`openai_runtime.py:518-524`).
   - Else, if nudges are left, append `NUDGE_TEXT` and continue.
   - Else stop.
7. **Tool calls**: run them **in order**. Each is wrapped in a
   `threading.Timer(remaining_s)` that calls `robo._stop_episode("timeout")`
   when the wall clock runs out mid-cell (`openai_runtime.py:217-245, 535-578`).
   A missing call id is filled in as `call_<request>_<index>` and written into
   the replayed assistant message (`openai_runtime.py:538-539`).
8. After the tool messages, the pending images go in one `user` message (§2.3).
9. `finish` recorded → stop. A `finish` whose arguments did not parse does
   not count (`openai_runtime.py:587-590`).
10. If every call in a reply had unparsable arguments, more than 3 times in a
    row → status `malformed` (`openai_runtime.py:591-600`).

Nudge text, verbatim (`openai_runtime.py:67-70`):

```text
The episode is not over: the simulator has not reported success and you have not called `finish`. Continue by calling the `python` tool, or call `finish`.
```

### 3.3 Retries and rate limits (`chat()`, `openai_runtime.py:394-456`)

**HTTP 429**
- Waited out without limit, as long as the episode still has time.
- Not counted against `retries`.
- Pause = `min(120, 5 × 2^min(n-1, 5))` × jitter in [0.5, 1.5): 5, 10, 20, 40,
  80, 120, 120, ... s. With jitter one wait can reach about 180 s.
- The wait sleeps in 1 s slices, so it can notice `should_stop`.
- The reason (`openai_runtime.py:58-61`): with about 40 episodes on one key,
  39 of 162 episodes died at their first request after ten quick 429s.

**Retryable failures**: transport exceptions (code 0), 408, 409, 425, and any
5xx.
- Up to 10 retries.
- Wait `min(60, 2 × attempt)` s.
- A failure that a retry recovers from is logged as a **warning**.

**Any other 4xx** (bad request, context overflow): fatal right away. The
message goes to `errors` and the episode ends with status `error`
(`openai_runtime.py:447-453`).

**Whole-planner retry in `play.py`** (`play.py:763-775`): if the runtime ended
"completed" with errors and **before any tool call**, the attempt is retried
after a 15 s sleep, up to `max_attempts = 3`. The episode state is untouched
at that point.

**Mid-episode provider failure**: the result becomes `status: "planner_error"`
when there is no finish and no success (`play.py:822-832`). Meaning: rerun the
episode, don't count it against the method.

### 3.4 Context management

None. The whole transcript (`transcript.messages`) is sent on every request,
with every card image and every `show()` image as base64
(`openai_runtime.py:399-400`). Nothing is cut, summarized or dropped, and
`generation.compactions` is hard-coded to 0 (`openai_runtime.py:629`).

Input tokens therefore grow roughly with the square of the number of turns.
A context overflow would be a non-retryable 4xx → `planner_error`.

The provider's own prompt caching shows up in `cached_input_tokens`. No cache
parameters are sent.

(Codex runtime only, for contrast: the paper's Codex runs set
`model_auto_compact_token_limit = 945000` so no episode was compacted.
`docs/guide/agents.md:36-39`.)

### 3.5 How the episode ends

Inside the loop (`openai_runtime.py:29-32`):

- `finish` called,
- text-only replies after all nudges are used,
- the 100-cell budget is spent plus one more reply,
- the wall clock runs out (→ `timeout`; the robot is stopped),
- `should_stop()`: the client ended the episode. Per PyRUA-Lean, it does that
  the moment the task is solved or the native-action budget is spent
  (`robodojo_xpl_rgb.py:163-166`; not verified against RoboDojo),
- provider failure,
- the malformed streak.

Then in `play_episode`:

1. `_conclude(backend)` → `Bridge.finish()` → `get_action` returns `[]`
   (`play.py:73-83, 804`; `hosts/xpolicylab_bridge.py:109-116, 188-193, 249-251`).
2. The client side, `deploy.py`:
   - `if not actions: break` (`PyRUA_Lean/deploy.py:106-107`),
   - `_judge_as_it_stands`: clears `success[env_idx]` and calls
     `is_episode_end()` once more, so RoboDojo's own check judges the scene as
     it stands (`deploy.py:79-91, 112-113`),
   - sends the verdict through `trial_end` (`deploy.py:114-122`).
3. `Bridge.episode_end` stores the verdict.
   `environment_success = backend.solved()` = `bridge.over["success"]`
   (`play.py:805`; `hosts/xpolicylab_robodojo.py:330`).

The model never sees the verdict.

Final `status` values (`play.py`):

| Status | Meaning |
|---|---|
| `completed` | normal end |
| `timeout` | wall clock spent |
| `call_budget` | cell budget spent without success (`play.py:806-812`) |
| `planner_error` | provider failed mid-episode |
| `error` | something else raised |
| `boot_error` | the episode never started |

### 3.6 Simulator time vs model time (XPolicyLab bridge)

The RoboDojo client calls `update_obs` and then `get_action`. The bridge
holds `get_action` for at most `poll_s` = 20 s, then answers
`[{"pyrualean": "wait"}]`. `deploy.py` asks again in a loop
(`hosts/xpolicylab_bridge.py:109-116`; `PyRUA_Lean/deploy.py:70-76, 103-105`).

So **the simulator does not advance while the model thinks**. A motion
primitive calls `Bridge.step(action)`, which hands over one joint action and
blocks until the next observation arrives (`xpolicylab_bridge.py:163-186`).

`deploy.py` puts the step count and step limit in
`obs["additional_info"]["pyrualean"]`, along with `pictures_behind` for
RoboDojo clients older than commit 6e3190f, whose images ran one observation
behind the state (`deploy.py:25-39`; `xpolicylab_bridge.py:75-107`; RoboDojo
issue 38 per PyRUA-Lean, not verified).

---

## 4. The sandbox (`sandbox.py`, `arms.py:134-200, 393-442`)

- **Execution**: in-process `exec` into one persistent `self._globals` dict
  (`arms.py:177-186, 421-425`).
  - If the last statement is an expression, it is popped and `eval`ed. A
    non-None value is returned as `value`, like a notebook
    (`arms.py:418-432`).
  - Each cell is compiled with filename `"<cell N>"`.
  - The cell source is also saved to `workspace/cell_NNN.py` (`arms.py:403`).
- **Predefined names**: `robo`, `math`, `time`, `display`, `log` (= `print`),
  `np` and `numpy`, `__name__ = "__policy__"` (`arms.py:178-193`). Not
  predefined: `ToolError`, `EpisodeFinished`, the result dataclasses.
  `pyrualean` is not an allowed import, so the model cannot write
  `except EpisodeFinished:`. Since `EpisodeFinished` is a `BaseException`, it
  escapes the cell and is reported as `episode_finished` (`arms.py:433-434`;
  `_backend.py:63-74`).
- **Allowed top-level imports** (`sandbox.py:31-72`): `__future__`, `abc`,
  `array`, `bisect`, `cmath`, `collections`, `contextlib`, `copy`, `cv2`,
  `dataclasses`, `datetime`, `decimal`, `enum`, `fractions`, `functools`,
  `heapq`, `io`, `itertools`, `json`, `math`, `numbers`, `numpy`, `operator`,
  `PIL`, `pprint`, `random`, `re`, `scipy`, `skimage`, `statistics`, `string`,
  `struct`, `textwrap`, `time`, `traceback`, `types`, `typing`, `warnings`.
  Also any `.py` module in the workspace. The check covers only the top-level
  name and absolute imports (`sandbox.py:119-132`). Anything else raises
  `ImportError("module 'x' is not available inside the policy sandbox; available: ...")`.
- **Builtins removed**: `exec`, `eval`, `compile`, `__import__` (replaced by
  the guard), `open` (replaced by the guard), `breakpoint`, `input`, `help`,
  `exit`, `quit` (`sandbox.py:76-78, 145-148`).
- **File access**: `open` resolves the path and raises `PermissionError`
  outside the workspace. File descriptors (ints) are refused
  (`sandbox.py:134-143`). The process `cwd` is set to the workspace
  (`play.py:598-602`).
- **Refused before running**: source that names any of `__builtins__`,
  `__closure__`, `__code__`, `__func__`, `__globals__`, `__import__`,
  `__loader__`, `__self__`, `__spec__`, `__subclasses__`, `__wrapped__`. The
  check is AST-based and counts attributes, bare names, and string constants
  (to catch `getattr(o, "__globals__")`) (`sandbox.py:85-99, 237-261`).
- **Audit only (not blocked)**: `audit_source` flags the following
  (`sandbox.py:151-234`):
  - imports outside the allowlist,
  - host attributes (`backend`, `ledger`, `toolkit`, `primitives`),
  - private attributes (`_x`),
  - escape names (`__class__`, `__dict__`, `__mro__`, ...),
  - probes (`getattr`, `dir`, `vars`, ...),
  - suspicious paths (absolute, `..`, `states.json`).

  The flags go to `tool_turns.json` and `result.generation.sandbox_flags`
  (`arms.py:286-300`; `play.py:798-803`). Private attribute access like
  `robo._backend` is flagged, not refused. In-process Python "cannot be
  sealed" (`sandbox.py:11`).
- **Exceptions**: `traceback.format_exc()`, trimmed to 4000 chars
  (`arms.py:437-438`). Model code frames show as `File "<cell N>", line L`.
  Inference: no source line is printed for them, because `<cell N>` is not in
  `linecache`, and host library frames do show. `SystemExit` →
  `"SystemExit: ..."`. `SyntaxError` → `"SyntaxError: ..."`.
- **stdout/stderr**: `contextlib.redirect_stdout/stderr` into `StringIO`,
  each trimmed to 8000 chars (head 4000 + tail 4000) (`arms.py:406, 422, 439-440`).
  Inference: the redirect is process-global, so prints from other threads
  during a cell are captured too.
- **Timeouts**: there is **no per-cell timeout** in the cells arm.
  `program_timeout_s` applies only to the `program` arm (`arms.py:490`). The
  only limit is the wall-clock timer, and it works only through `robo`: it
  makes the next primitive raise `EpisodeFinished("timeout")` and cancels the
  one in flight (`_robot.py:146-152, 264-266`; `openai_runtime.py:217-245`).
  Inference, not run: a pure-Python infinite loop in a cell would hang the
  episode.
- **Locking**: `execute_tool` holds a lock, so calls are serialized
  (`arms.py:263-301`).

---

## 5. What gets recorded per episode

Run directory:
`<result_dir>/<task>_l<layout>_s<eval_seed>-<unix time>/` (`PyRUA_Lean/model.py:160`).
`result_dir` defaults to `./results` (deploy.yml:42; `PYRUALEAN_RESULT_DIR`
overrides it).

| Path | Content | Written at |
|---|---|---|
| `result.json` | the verdict and the whole run record (fields below) | `play.py:868-870` |
| `prompt.txt` | exact prompt text | `play.py:634` |
| `card.json`, `card/cam_*.png` | task card and the 3 step-0 images sent with the prompt | `hosts/xpolicylab_robodojo.py:449-484` |
| `steps/NNNN/cam_*.png` | images of every recorded step (start, then after each move_pose / grip / home) | `hosts/robodojo_native.py:86-126` |
| `workspace/cell_NNN.py` | every cell's source, plus files the model wrote | `arms.py:403` |
| `tool_turns.json` | per tool call: index, tool, elapsed_s, ok, moved, env_steps, terminated, sandbox_flags | `arms.py:287-298`, `play.py:859-861` |
| `calls.jsonl` | ledger: every `robo.*` primitive call (index, tool, kwargs, started_at, elapsed_s, ok, stateful, env_steps, error, summary) | `_backend.py:114-176`, `play.py:862` |
| `messages.json` | full transcript as sent, images swapped for file refs; includes `reasoning_content` | `openai_runtime.py:604-607` |
| `images/NNN_<name>.png` | every image sent to the model (card images first) | `openai_runtime.py:163-174` |
| `openai_events.jsonl` | one line per event: `request` (attempt, status_code, latency, ok, error), `assistant` (tool names, chars, reasoning_chars, finish_reason, usage), `tool` (elapsed, ok, images), `nudge` | `openai_runtime.py:328-337, 425-433, 502-511, 570-578` |
| `openai_stderr.txt` | created empty | `play.py:641-644` |
| `last_message.md` | last non-empty assistant text | `openai_runtime.py:608` |

`host.json` and `robodojo_eval_client.log` are written only when the host
starts its own client. In XPolicyLab bridge mode it does not
(`hosts/xpolicylab_robodojo.py:362-364, 404-426`).

`result.json` holds:

- **Outcome**: `status`, `reason`, `environment_success`, `finish`.
- **Counts**: `calls` (ledger length), `stateful_calls`, `env_steps`,
  `env_steps_total`, `tool_turns`.
- **Timing**: `policy_wall_s`, `startup_s`, `total_wall_s`.
- **Run info**: `planner_attempts`, `notes`, `prompt` {chars, sha256, images},
  `host` {python, primitive_set, runtime, base_url, sandbox description,
  boot_options}.
- **`generation`** (`openai_runtime.py:610-649`):
  - tokens: `input_tokens` (includes cached), `cached_input_tokens`,
    `output_tokens`, `reasoning_output_tokens`, `total_tokens`,
  - requests: `requests`, `request_profile` (cumulative prompt tokens per
    request), `request_latency_s`, `finish_reasons`,
  - calls: `turns`, `tool_calls` {python: n, finish: n}, `tool_requests`,
  - problems: `errors`, `warnings`,
  - `messages`, `images_sent`, `options` (every loop setting, incl. `extra_body`).

Careful: `generation.requests` counts **every HTTP attempt**, 429s and
retries included (`openai_runtime.py:423`). The number of successful model
replies is `len(request_latency_s)` (or `len(finish_reasons)`).

RoboDojo's client keeps its own records under `eval_result/` of its checkout
(`docs/robots/robodojo.md:117-121`).

---

## 6. Token, call and cost numbers

All are the authors' numbers, not verified.

RoboDojo (GPT-6 Astra, seed 0, 42 tasks, 2,100 episodes):

| Number | Value | Source |
|---|---|---|
| LLM calls per episode | **25.7** on average | `docs/robots/robodojo.md:134` |
| LLM calls per episode | "about 25 ... and 13 minutes ... about $2.4 at GPT-6 Astra's gateway price" | `docs/robots/robodojo.md:75` |
| Model replies that call a tool | "at most 100 ... (23 on average)" | `integrations/xpolicylab/SUBMISSION.md:46` |
| Input tokens per episode | "about 0.75 M" | `SUBMISSION.md:47` |
| Cost / time per episode | "about 2.5 USD and 13 minutes" | `SUBMISSION.md:48` |
| One eval seed (2,100 episodes) | "on the order of 5,000 USD ... about a day with 16-24 tasks in parallel" | `SUBMISSION.md:48-49` |
| Result | SR 51.62 % avg (Score 58.20); official evaluation 50.35 % | `docs/robots/robodojo.md:125-134`, `docs/papers/pyrua-lean.md:134-137` |

The two call counts (25.7 vs 23) probably count different things: all LLM
calls vs. replies that call a tool. Not verified.

Code cells vs tool calling (same GPT-6 Astra planner; per solved episode, on
instances both solved; `docs/papers/pyrua-lean.md:118-126`):

| Benchmark | LLM calls | Input tokens | Cost |
|---|---|---|---|
| LIBERO-PRO | 21.4 → 8.4 | 1.23M → 273k | $2.49 → $0.79 |
| RoboTwin 2.0 | 12.2 → 8.9 | 415k → 245k | $1.00 → $0.66 |
| RC365 atomic | 10.4 → 5.6 | 261k → 171k | $0.62 → $0.54 |
| RC365 composite | 28.4 → 14.9 | 1.22M → 603k | $2.01 → $1.25 |
| All | 17.0 → 8.7 | 788k → 276k | $1.63 → $0.74 |

Rough consistency check (our arithmetic): 0.75M input tokens over ~23-26
requests is about 30k tokens per request on average. That fits a prompt of
about 11k text tokens plus 3 images, growing as history and images pile up.

---

## 7. What a minimal clean reimplementation needs

### 7.1 Components

1. **Robot API object (`robo`)**
   - Task-space primitives: `move_to(xyz, arm, gripper, pitch, yaw, roll, path)`
     with IK inside, `set_gripper(arm, cmd, opening)`, `home(arm)`.
   - Perception: `locate(text, camera)` (SAM3 masks → 3D extent from several
     RGB views), `segment`, `back_project`.
   - Observation: `state()`, `image(cam)`, `show(cam)`, `camera_meta(cam)`.
   - Every method returns a frozen dataclass. A docstring on every public
     method; host-only members start with `_`.
   - A call ledger.
   - `EpisodeFinished(BaseException)` for budget / timeout / cancel.
   - No `done` attribute on RoboDojo: make it raise, not return False.
2. **Prompt builder**
   - Contract text, then an API reference generated from the class with
     `inspect`, then one knowledge markdown, then the task card.
   - One string, sent as **one `user` message** with the 3 step-0 PNGs.
3. **Cell executor**
   - A persistent globals dict, guarded `__import__` and `open`, an AST check
     for dunder escapes, trailing-expression echo.
   - stdout/stderr capture with head+tail trimming.
   - A JSON result: `cell`, `stdout`, `stderr`, `exception`, `value`,
     `elapsed_s`, `images`.
   - `show()` / `display()` queues drained after each cell.
4. **Chat loop**
   - OpenAI chat-completions with tools `python` and `finish`.
   - Tool messages first, then one images `user` message.
   - Nudges, cell budget, wall-clock timer, 429 and 5xx handling,
     a should-stop hook.
5. **XPolicyLab adapter**
   - `Model` (reset / update_obs / get_action / on_trial_end).
   - A bridge with a condition variable: `step(action)` blocks until the next
     obs; `get_action` answers WAIT after `poll_s`, and `[]` once finished.
   - The `deploy.py` loop: re-ask while WAIT, stop on `[]`, judge as it
     stands, send `trial_end`.
6. **Recorder**: the run-directory layout of §5.

### 7.2 Essential values

`max_turns` 100 · `budget_s` 5400 (not in prompt) · `max_tokens` 8192 ·
`reasoning_effort` "high" (`extra_body`) · `tool_choice` auto ·
temperature unset · `nudges` 20 · images on-demand, native 640x480 PNG
· feedback pure · request timeout 900 s · 10 retries · 429 waited out (cap
120 s + jitter) · tool text cap 20,000 chars · stdout/stderr 8000 · traceback
/ value 4000 · `poll_s` 20 · `wrap_up_s` 30 · first-obs boot timeout 1500 s
(`hosts/xpolicylab_robodojo.py:72`) · `eval_batch: false`, `action_type: joint`.

### 7.3 Non-obvious things they solved (worth copying)

- **Images vs. the OpenAI schema.** A `tool` message cannot hold images. A
  `user` message may not sit between an assistant's `tool_calls` and its
  `tool` replies. So batch all of a turn's images into one `user` message
  after the last `tool` reply (`openai_runtime.py:529-586`).
- **Replay hygiene**:
  - turn `content: null` into `""` for text-only replies,
  - make up and write back missing `tool_call` ids,
  - don't send `max_tokens` when it is 0 (o-series models reject it),
  - don't replay reasoning (`openai_runtime.py:406, 486-499, 538-539`).
- **Rate limits are not failures.** Back off without limit within the
  episode's time. The reason: one 40-episode run lost 39/162 episodes to quick
  429 give-ups (`openai_runtime.py:58-62`).
- **Infra failure ≠ policy failure**:
  - `planner_error` for a provider failure mid-episode,
  - a whole-attempt retry if the planner died before touching the robot
    (`play.py:763-775, 822-832`).
- **The wall clock inside a long cell.** A timer that stops the robot, so the
  next primitive raises (`openai_runtime.py:217-245`).
- **`EpisodeFinished` is a `BaseException`**, so the model's
  `except Exception` blocks don't swallow it (`_backend.py:63-74`).
- **No fake success flag on RoboDojo.** `robo.done` raises, so a
  `while not robo.done` loop cannot spin through the budget
  (`robodojo.py:640-651`). The contract says success is judged at the end.
- **Don't reveal the cell budget number.** Say only that it is limited, and
  give one grace reply after it is spent so the model can call `finish`
  (`arms.py:680-685`; `openai_runtime.py:371-373`).
- **Stop spending tokens when the client has already ended the episode**
  (`should_stop`, `openai_runtime.py:463-464, 384-392`).
- **Don't let the client time out while the model thinks.** WAIT polling with
  `poll_s` (`xpolicylab_bridge.py:109-116`). End early with "judge as it
  stands" (`deploy.py:79-91`).
- **Ask for images, don't push them.** `on-demand` images keep the token
  count down. The contract tells the model to check in code and look only
  when a decision depends on the picture (`arms.py:574-582`).
- **Generate the API reference from the code**, so docs cannot drift. The
  no-VLA string edits must match exactly once (`prompt.py:157-163`).
- **Pair images with the state they show** on older clients
  (`pictures_behind`, `xpolicylab_bridge.py:80-104`).
- **Process isolation of the agent's environment.** This matters for the
  Codex/Claude runtimes, not openai (`play.py:216-283`).

### 7.4 Gotchas we found in the reference (avoid, or decide on purpose)

Found by reading the code; none were confirmed by running it.

1. **The tool descriptions are static.** They promise robot state and images
   on motion, and `finish` mentions `terminated=true`. Both contradict the
   pure / on-demand / RoboDojo contract (`arms.py:204-236`).
2. **`result.json` shows `reasoning_effort: "xhigh"`** while requests carry
   `"high"`. Read `generation.options.extra_body` (`play.py:454, 547`;
   `model.py:162-178`).
3. **No context management.** Image-heavy 100-cell episodes resend everything
   each time, and an overflow ends the episode as `planner_error`
   (`openai_runtime.py:399-400, 447-453, 629`).
4. **No per-cell timeout for pure computation.** The timer only stops `robo`
   calls (`openai_runtime.py:217-245`).
5. **`ToolError` / `EpisodeFinished` are documented but not in the
   namespace**, and `pyrualean` is not importable (`arms.py:178-193`;
   `sandbox.py:31-72`). The model can only catch them by base class.
6. **`generation.requests` includes failed attempts.** Use
   `len(request_latency_s)` for the number of LLM calls.
7. **Process-global side effects** (in-process exec): `os.chdir(workspace)`
   (`play.py:602`), and `redirect_stdout` captures every thread (inference).
8. **Small text mismatches**:
   - `move_to` docstring "about 2.5 cm ... per native action"
     (`robodojo.py:930`) vs knowledge "about 2 cm" (`knowledge/...-novla.md:40`),
   - the API reference's "planar move over 0.30 m" example is LIBERO's
     (`prompt.py:229-230`),
   - the card repeats the budget twice (`hosts/xpolicylab_robodojo.py:472`,
     `prompt.py:358`),
   - the runtime docstring mentions "native 1024 px", which is LIBERO's;
     RoboDojo images are 640x480 (`openai_runtime.py:299-300`).
9. **A planner retry overwrites some records.** `run_openai_agent` reuses
   `out_dir`: `messages.json` and `images/NNN_*` are overwritten while
   `openai_events.jsonl` is appended (inference from
   `openai_runtime.py:163-174, 308, 604`).
10. **Images are sent without `detail`.** How the gateway / GPT-6 Astra
    tokenizes a 640x480 PNG at its default: not verified.

### 7.5 Reproducing the prompt offline

The reference library can render the exact prompt without a simulator. In a
throwaway script:

- put `third_party/pyrua-lean/src` on `sys.path` and set
  `sys.dont_write_bytecode = True`, so `third_party` is not modified,
- call `arms.arm_contract("cells", budget_s=5400, max_env_steps=<limit>, max_programs=None, images="on-demand", feedback="pure", budget_mode="calls", robot=arms.robot_words(get_adapter("robodojo_xpl_rgb"), "no-vla"))`,
- then `prompt.api_reference(adapter.robot_cls, primitives="no-vla")`,
  `prompt.knowledge_text("robodojo_xpl_rgb", "no-vla")` and a
  `prompt.TaskCard(...)`,
- join them as `play.build_prompt` does (`play.py:151-158`).

`play.build_prompt` itself pulls in heavier imports; the pieces above need
only numpy.
