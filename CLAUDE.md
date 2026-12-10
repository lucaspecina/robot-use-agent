# robot-use-agent

A "robot-use agent": a VLM looks at the robot's cameras, writes code against a
small task-space library (poses + gripper + 3D object location), and an IK
layer turns poses into joint commands.

This is mostly a **learning project**. First step: a baseline that reproduces
PyRUA-Lean (arXiv 2610.01939) on the RoboDojo benchmark. Then improve on it.

## Read first

- `docs/walkthrough.md`: the whole project explained from scratch, in plain
  language (start here).
- `docs/project-context.md`: the idea, the benchmark, the baseline, related work,
  open questions and decisions from the first conversation.
- `docs/status.md`: what is done, verified, blocked, and next.
- `docs/architecture.md`: how the parts fit, and where we differ from PyRUA-Lean.
- `docs/research/`: detailed notes on PyRUA-Lean and RoboDojo/XPolicyLab, with
  file:line references into `third_party/`.

## Layout

- `src/robot_use_agent/`: our system. `agent/` (loop, sandbox, prompt, knowledge),
  `llm/`, `kinematics/arx_x5.py`, `perception/` (camera, locate, sam3),
  `benchmarks/robodojo/` (robot = the `robo` API, bridge, env, episode).
- `adapters/xpolicylab/RobotUseAgent/`: the XPolicyLab policy folder, symlinked
  into RoboDojo's XPolicyLab by `scripts/link-adapter.sh`.
- `third_party/` (gitignored): RoboDojo, XPolicyLab, PyRUA-Lean, cloned as
  published. Never edit them.
- `.env` (gitignored): LLM endpoint, key, model name.

## Commands

- Tests (offline, ~25 s): `.venv/bin/python -m pytest -q`
- Real model + fake simulator: `.venv/bin/python scripts/smoke_fake_episode.py`

## Principles

- The benchmark stays exactly as published. This repo holds the system; a thin
  adapter connects it to each benchmark (and later to a real robot).
- Don't state facts about RoboDojo, XPolicyLab, or PyRUA-Lean without checking
  the actual repos/papers. Say "not verified" when unsure.
- Docstrings of `RoboDojoRobot`'s public methods and result types are the model's
  documentation (the prompt is generated from them). Internal things start with `_`.
- GPT-6 Astra on Azure needs the Responses API for tools + reasoning
  (`LLMClient(api="responses")`, the default).
