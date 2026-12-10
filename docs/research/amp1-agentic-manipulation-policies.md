# AMP1: "On Agentic Manipulation Policies" (Apple, arXiv 2611.09892)

Read on 2026-11-25 (arXiv v4, 24 Nov 2026, 31 pages). Section and figure numbers
refer to the paper. Code: https://github.com/apple-aiml-research/ml-amp (public,
created 2026-11-07, custom licence "NOASSERTION" on GitHub: not checked). Project
page: https://apple-aiml-research.github.io/ml-amp/.

The plain-language version, with the comparison to PyRUA-Lean, is in
[walkthrough.md §9](../walkthrough.md#9-apples-amp1-the-same-idea-a-different-philosophy).

## The claim

A generalist model commanding the manipulator directly through code ("agentic
manipulation policy", AMP) is more reliable than robot-trained policies (VLAs,
WAMs). AMP1 is their reference harness; it runs unchanged on single-arm, bimanual
and mobile robots (only the robot description and cameras change).

## The harness (Sec. 4A-4B, Fig. 6)

- **One persistent Python interpreter** + an SDK, plus auxiliary tools (reload a
  saved image, end the episode). Each call returns printed output, errors, the
  images the code displayed, then remaining control steps and wall-clock time.
- **Images on demand:** an image enters the context only when the code displays it;
  old images are replaced by pointers to saved files when the context holds too many.
- **Sensing:** `observe()` (instruction, state, remaining steps), `rgb()`, `depth()`,
  intrinsics and camera pose, `cloud()` (fused coloured point cloud), helpers to
  project and back-project points.
- **Perception (scene model):** fused point cloud → voxels → connected clusters
  (split at contacts and sharp colour changes) → each object's height map extruded
  into a closed mesh. Objects get IDs, labels (colour and dimensions), centroids and
  boxes, and are tracked across updates. The model can list, filter, render
  (`render()`, `annotate()` on real images), and **correct** the map
  (`segment()` from a pixel, `define_object()`, `forget_object()`). The prompt tells
  it to check the map against images and repair it rather than work around it.
- **Motion (basic harness, the default):** the model writes **timed TCP waypoints**
  (pose, arrival time, gripper open/closed). The harness interpolates (position and
  orientation separately, quintic time scaling), solves IK at every control step by
  **damped least squares seeded with the previous step**, and executes only if every
  step is within pose tolerance and joint speed limits; otherwise it refuses with the
  reason and the failing steps. Collision checking (spheres on the arm vs the
  perceived objects) is available but left to the model (`check_collision()`).
  `preview()`, `move_to()`, `gripper()`, `home()`, `hold()`.
- **No grasp, place or push functions** in the basic harness. The model writes them
  itself, anew each episode (Fig. 3E: "measure container" in 66% of episodes, "align
  grasp with object's axes" 61%, "repair a refused plan" 40%, "diagnose a failed
  motion" 39%).
- **Assistive harness (ablation):** adds ranked grasp/place poses and planned
  collision-free pick-and-place routines that retry internally.

## Results

- **RoboLab-120** (Isaac Sim, Franka, 120 tasks × default/vague/specific
  instructions, depth and exact calibration given): 85.6% with Gemini 4 Argon,
  82.8% with Opus 5.5. Best leaderboard entries: SenseNova-RoboRSI (GPT-6 Astra
  agent) 57.1%, Lakeside 51.0%, best VLA 49.2%, best WAM 42.9%. Astranomy (NVIDIA,
  GPT-6 Astra, one end-effector step per call, no code) 74.8%. Of Opus 5.5's 206
  failures, 135 trace to the benchmark (ungraspable geometry/mass, flaky verifier).
- **CaP-Gym:** LIBERO-PRO 95.2%, robosuite 100.0%, BEHAVIOR-1K 96.0% (Gemini 4
  Argon), all zero-shot.
- **Real robot** (Franka FR3 + Robotiq, DROID-like, 3 robot instances, 12 tasks × 9
  trials, Opus 5.5 high reasoning): 104/108 with error recovery, 94/108 without.
  π0.5 27.8%, FLUX 3 Action 45.4%. Mean time to success 280 s, of which 211 s
  reasoning (Tab. 1).

## Ablations (RoboLab-120, Sec. 2D, Fig. 5)

- **Model dominates:** 13 models, from 12.8% (Qwen3.6-35B-A3B) to 85.6% (Gemini 4
  Argon). Claude: Opus 5.5 82.8, Haiku 5.5 51.6, Opus 4.5 35.2.
- **Reasoning helps all:** up to +17.2 points (Sonnet 5.5), +14.6 (Opus 5.5).
- **Assistive routines:** the four strongest models lose up to 7.5 points with them;
  the six weakest gain, up to 17.6. Reason given: the routines hide failures the
  strong models could observe and correct.
- **Senses (Opus 5.5):** RGB+calibration+depth+perception tools 82.8% → without
  tools 81.9% → without depth 81.1% → without calibration 75.8%; model calls per
  episode 34.8 → 38.7 → 46.3 → 53.5. The model triangulates across zoomed crops
  without depth, and self-calibrates the wrist camera (SIFT across images at known
  gripper poses, least squares) without calibration (Sec. S4.1). Haiku 5.5 with RGB
  only: 10.7%.
- **Text instead of images:** Opus 5.5 75.8% → 36.8% (contradicts CaP-X's advice).
- **One camera is enough for a strong model:** all 82.8, scene cameras only 80.8,
  wrist only 80.0 (it pulls the arm back to see more).
- **Harness vs harness, same model:** on a 30-task subset, AMP1 + Opus 5.5 84.7% vs
  Astranomy + Opus 5.5 25.3% (Sec. 3A).
- **Cost (Sec. S7):** Opus 5.5, USD 1.39 per RoboLab episode at list price
  (Astranomy reported USD 36.40 with GPT-6 Astra).

## Learning from experience: AMP1+ on RoboDojo (Sec. 2C, 4E, Fig. 4)

- **RoboDojo protocol they used:** RGB only, no depth, no calibration ("following
  the input protocol of the GPT-6 Astra entry", ref. 58: arXiv 2609.24170, submitted
  by the RoboDojo authors). Each instruction comes with a **task recipe** (scene
  description and scoring rubric); four tasks have extra notes (e.g. hold still
  during the demonstration, the conveyor doesn't stop). Leaderboard-style scoring
  (mean over tasks per category, then over the 5 categories).
- **Memory M:** a folder the agent reads at the start of every episode; no format
  imposed. In practice a Markdown file of notes + a Python library it can import.
- **Few-shot:** rounds of B = 4 parallel episodes on new layouts of the same task,
  binary reward only. After each round one instance reflects on all rewards and
  transcripts so far, writes M(k+1), and decides whether to stop. Budget N = 48
  episodes (≤ 12 rounds). Practice on seed 0, run 5 times per task, the run with the
  best seed-1 success selected, reported on seed 2.
  Result: **26.4% zero-shot → 84.1%** (top leaderboard entry Q0-Preview 68.9%;
  PyRUA-Lean 50.4% in their chart). 26 of 42 tasks stopped practising early. Model
  calls on successful episodes roughly halve by round 2 (code libraries in 39 of 42
  memories).
- **Variants:** memory as code only 81.0%, notes only 82.2%; imposing the
  restriction only at evaluation: 64.0% / 71.2%. Batch size 1-8 barely matters
  (80.4-84.1%). Weaker models gain less from their own practice (Sonnet 5.5 47.2%,
  Haiku 5.5 19.8%) but use Opus 5.5's memory well (69.5%, 42.7%).
- **Continual learning:** one pass over the 42 tasks in random order, one episode
  each, memory carried and told to keep only general lessons: 26.4% → **57.6%**.
  Unseen segments benefit (S4: 24% → 47% after S1 only); earlier gains are kept.
  What it writes first: coordinate frames, limits, how to cope without depth and
  calibration, basic grasp/place code.
- **RoboDojo setup they report:** physics 250 Hz, control 25 Hz, head camera and two
  wrist cameras at 640 × 480.

## Running it on RoboDojo (from their README, not tried)

```bash
uv run amp eval robodojo --harness amp1_basic_rgb_only_nocal_rdrecipe_rdnotes --model opus-5.5 \
    --reasoning high --corpus robodojo-seed2 --episodes 50 --gpus auto --output runs/robodojo
```

Install steps in their `docs/robodojo.md` (section 1). Not read in detail yet.

## Relevance to this project

- **Confirms the core design** we copy from PyRUA-Lean: code in a persistent
  interpreter, images on demand, task space with the harness's own IK.
- **Opposite bet on the library:** they argue for raw tools and no manipulation
  helpers (for strong models). PyRUA-Lean's `move_to` and `locate` are mid-level
  (no grasp planner either), with RoboDojo lessons built in. Which is better on
  RoboDojo for GPT-6 Astra is an open question: their zero-shot RoboDojo number
  (26.4%, Opus 5.5) is half of PyRUA-Lean's, but the setups differ in model, depth,
  calibration and recipes.
- **Memory is the obvious improvement to try** on top of our baseline, but costly:
  up to 48 practice episodes per task, ×5 runs.
- **Open questions (not verified):** whether their task recipes match what
  PyRUA-Lean's task card gives; which RoboDojo commit they ran; the cost of a
  RoboDojo practice run.
