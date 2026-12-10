# Project context

Saved from the first conversation (2026-11-20) so later sessions don't start
from scratch. Everything below comes from Lucas's notes. **None of the claims
about papers, repos, or benchmarks have been verified yet.**

## Goal

Mostly for learning. First build a **baseline** that closely reproduces an
existing paper, then improve on it.

## The idea

A system along the lines of Google's Gemini 4 Hydrogen: a vision-language
model (VLM) looks at the robot's cameras, reasons about the task, and writes
code. That code calls functions that work in **task space** (poses: where the
gripper should go and how it should be oriented). An **inverse kinematics (IK)**
layer turns those poses into joint commands. The VLM never deals with joint
angles directly.

This kind of system is starting to be called a **"robot-use agent"**, by
analogy with computer-use agents: the LLM uses the robot as a tool.

## The benchmark: RoboDojo (arXiv 2607.04434)

- 42 simulated tabletop manipulation tasks on a two-armed ARX X5 robot.
- Tasks grouped by capability: generalization, precision, long-horizon,
  memory, and open (new tasks combining skills).
- Runs on Isaac Sim 5.1 + Isaac Lab 2.3. Also has a real-robot track run
  remotely on their robots.
- The RoboDojo repo is evaluation-only. Policies plug in through a separate
  repo, **XPolicyLab**, where each policy is a small adapter folder.
- Simulator and policy talk over websocket: the simulator sends camera images
  and robot state and asks for the next actions. Actions can be joint-space or
  end-effector.
- Ships ~3,500 demonstrations for imitation learning.
- No published reward function: only per-task success checks and a
  partial-progress score.
- Official leaderboard runs through their cloud evaluation, with anti-cheating
  checks.

## How the work is organized

The benchmark is someone else's exam: it stays exactly as published, otherwise
the numbers can't be compared with anyone else's. **This repo holds the system
itself**; a thin adapter connects it to each benchmark. That matters because
the same system should later run on other benchmarks and eventually on a real
robot.

## The baseline: PyRUA-Lean

Paper: "Fewer Tokens, Better Action: GPT-6 Astra Robot Agents with 14% Higher
Success Rate but 65% Fewer Tokens" (arXiv 2610.01939).

- The LLM (GPT-6 Astra) writes Python against a small library: move each arm
  to a pose (IK inside), operate the gripper, and locate objects in 3D from
  camera images with SAM 3.
- It sees only RGB images and the robot's own joint and end-effector state. No
  simulator ground truth.
- Reported on RoboDojo: **51.6%** average success. The same model sending poses
  directly, without code: **22.5%**.
- Repo listed in the paper: github.com/DAGroup-PKU/PyRUA-Lean (not looked at
  yet).
- The paper's own weak spots: precision and contact-heavy tasks.

The direction for improving on the baseline isn't decided. The hope is that the
baseline's failures will point the way.

## Related work

- **PEAR** (arXiv 2611.18562): the opposite route, no code. Trains an
  open-weight model with RL in simulation (LIBERO and RoboDojo) to output the
  next end-effector pose change directly; IK on the robot side turns it into
  joint angles.
- **GPT-6 Astra sending poses directly**: the 22.5% figure above.
- **Gemini 4 Hydrogen**: evaluated on Artificial Analysis Robotics 0.1 (a real
  arm, eight tabletop tasks) and ERQA (spatial reasoning), not on RoboDojo.
- **AMP1** (Apple, arXiv 2611.09892, read 2026-11-25): the same core (code in a
  persistent interpreter, images on demand, harness-side IK) with the opposite
  bet on the library: raw tools, a depth-based scene map, no grasp/place helpers,
  and optional memory across episodes (AMP1+). Notes:
  `docs/research/amp1-agentic-manipulation-policies.md`.
- **PyRUA-RSI**: PyRUA-Lean's `robo` API with one fixed program per RoboDojo task
  and no model: 82.8% (seed 0), 80.7% (seed 2). Shows the tools aren't the limit.
- **Astranomy** (NVIDIA): GPT-6 Astra commanding one end-effector step per call,
  no code. Evaluated on RoboLab-120, not RoboDojo.
- **Lineage**: goes back to Code-as-Policies (2022). Recent frameworks in the
  same spirit: CaP-X and RPent.

## Open questions (not confirmed)

- How RoboDojo executes end-effector actions, and whether it does the IK
  itself.
- Whether RoboDojo runs on the Windows workstation (its scripts are bash). The
  MacBook (M1 Pro) can't run Isaac Sim.
- Cost: a full run is 2,100 episodes at roughly 26 LLM calls each.

### Answers found (2026-11-20, from reading the code; details in docs/research/)

- **EE actions:** RoboDojo does the IK itself, with cuRobo, one solve per arm per
  action from 32 seeds; a failed solve silently holds the arm and still costs an
  action. PyRUA-Lean avoids it (sends joint targets from its own IK); so do we.
- **Workstation:** it runs Ubuntu 24.04 (not Windows), so the bash scripts run.
  But its GPU (RTX 4000 Ada) has 12 GB; RoboDojo asks for ≥ 16 GB, and SAM3 needs
  8-10 GB more. See docs/status.md for the options.
- **Cost:** PyRUA-Lean reports ~25 LLM calls, ~13 min and ~USD 2.4 per episode,
  so ~USD 5,000 per full seed (2,100 episodes).
- **PyRUA-Lean's repo** ships a complete RoboDojo adapter (see
  docs/decisions/0001-reference-run-and-own-implementation.md).

## Decisions so far

- **Repo name: `robot-use-agent`** (renamed from `vlm-posespace-research` on
  2026-11-20). Reasoning: the name should describe what the repo holds the
  longest. Not the benchmark (RoboDojo lives in its own repo and others will
  follow) and not the baseline (PyRUA-Lean is only the starting point). What
  lasts is the system: a VLM that uses the robot as a tool by writing code.
