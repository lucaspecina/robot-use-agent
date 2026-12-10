# robot-use-agent

A language model drives a two-armed robot by writing Python against a small
task-space API (`robo.locate`, `robo.move_to`, `robo.set_gripper`, ...); inverse
kinematics turns poses into joint commands. A lean, learning-oriented rebuild of
PyRUA-Lean ([arXiv 2610.01939](https://arxiv.org/abs/2610.01939)), evaluated on
[RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) through XPolicyLab.

- How it's built: [docs/architecture.md](docs/architecture.md)
- Where it stands: [docs/status.md](docs/status.md)
- Why: [docs/project-context.md](docs/project-context.md)

```bash
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m pytest -q                      # offline tests
.venv/bin/python scripts/smoke_fake_episode.py     # real model, fake simulator (.env needed)
```

Licensed under the Apache License 2.0 (see `LICENSE`). Constants and logic adapted from
PyRUA-Lean are Apache-2.0 too; see `NOTICE` and the file headers.
