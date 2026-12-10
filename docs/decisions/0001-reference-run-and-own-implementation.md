# 0001 — Two tracks: run the reference, build our own

Date: 2026-11-20. Status: proposed (made while Lucas was away; open to change).

## What we found

The PyRUA-Lean repo (github.com/DAGroup-PKU/PyRUA-Lean, cloned in
`third_party/pyrua-lean`) is not just a paper artifact. It ships a complete,
working RoboDojo integration:

- `integrations/xpolicylab/PyRUA_Lean/`: the XPolicyLab policy folder
  (`model.py`, `deploy.py`, `deploy.yml`, install and eval scripts).
- `src/pyrualean/`: the agent loop, the sandbox, the prompt, the `robo` API,
  kinematics, SAM3 perception, ~23k lines that cover five benchmarks.
- Results: 51.62% (their run) and 50.35% (official run by the RoboDojo team).

So "build a baseline that follows the paper closely" can mean two different
things, and both are useful.

## The decision

**Track A: the reference run.** Install RoboDojo and run PyRUA-Lean's adapter
exactly as published, unchanged. This tells us:

- whether the whole stack (Isaac Sim, SAM3, GPT-6 Astra on Azure) runs on our
  hardware,
- what an episode really costs and how long it takes,
- the number our own implementation must match.

**Track B: our own implementation** in `src/robot_use_agent/`. A lean rewrite of
the same idea, written to be read and changed:

- benchmark-agnostic core (agent loop, `robo` API, kinematics, perception),
- a thin RoboDojo adapter (an XPolicyLab policy folder),
- each part checked against PyRUA-Lean's equivalent (same inputs, compare
  outputs), so we know where we differ and why.

## Why not only one of them

- **Only Track A:** we'd get the number, but improving on it means editing a
  large codebase built for five benchmarks, which is hard to learn from.
- **Only Track B:** if our number came out lower, we couldn't tell whether the
  cause was our code or our setup (GPU, model version, API endpoint).

Track A first gives Track B a ground truth to compare against.

## Licensing

PyRUA-Lean is Apache-2.0. Where we port constants or code (camera constants,
arm geometry), we say so in the file header and keep their NOTICE.
