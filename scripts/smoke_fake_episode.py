"""End-to-end smoke test of the whole adapter, with the REAL model and a FAKE simulator.

Runs exactly the code paths of an evaluation (our deploy.py loop on the "client" side,
our model.py + bridge + agent loop on the "server" side) but in one process: the
model_client calls Model's methods directly instead of over a websocket, and the
simulator is FakeEnv (kinematics only: no objects, grey images, no perception).

    .venv/bin/python scripts/smoke_fake_episode.py [--cells 6] [--effort low]

Costs a few LLM calls. Output: runs/smoke-<time>/ (cells, transcript, result).
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "third_party" / "robodojo")]  # XPolicyLab package

from robot_use_agent.benchmarks.robodojo.env import FakeEnv


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeTaskEnv:
    """Looks like RoboDojo's TASK_ENV to deploy.py, backed by FakeEnv."""

    def __init__(self, sim: FakeEnv, task_name: str):
        self.sim = sim
        self.step_lim = sim.step_limit
        self.task_name = task_name
        self.eval_seed = 0
        self.env_seeds = [0]
        self.success = [True]   # RoboDojo: True = "not failed yet"
        self.end_flag = [False]

    @property
    def take_action_cnt(self):
        return [self.sim.step_count]

    def get_obs(self):
        obs = self.sim.observation()
        obs.pop("additional_info", None)   # deploy.py adds its own
        return obs

    def take_action(self, action):
        if not self.sim.over:
            self.sim.step(action)

    def is_episode_end(self):
        if self.sim.step_count >= self.step_lim or not self.success[0]:
            self.end_flag[0] = True
            self.success[0] = False
        return self.end_flag[0]

    def get_running_env_idx_list(self):
        return [] if self.end_flag[0] else [0]


class DirectClient:
    """model_client.call(...) straight into Model, as XPolicyLab's server would."""

    def __init__(self, model):
        self.model = model

    def call(self, func_name, obs=None):
        if func_name == "reset":
            return self.model.reset()
        if func_name == "update_obs":
            return self.model.update_obs(obs)
        if func_name == "get_action":
            return self.model.get_action()
        if func_name == "trial_end":
            return self.model.on_trial_end(obs)
        raise ValueError(func_name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", type=int, default=6)
    ap.add_argument("--effort", default="low")
    args = ap.parse_args()

    for line in (REPO / ".env").read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

    adapter = REPO / "adapters" / "xpolicylab" / "RobotUseAgent"
    model_mod = load("rua_model", adapter / "model.py")
    deploy_mod = load("rua_deploy", adapter / "deploy.py")
    out = REPO / "runs" / f"smoke-{int(time.time())}"
    model = model_mod.Model({
        "action_type": "joint", "segmenter": "none", "max_cells": args.cells,
        "reasoning_effort": args.effort, "poll_s": 2.0, "result_dir": str(out),
    })
    instruction = ("Point the right gripper straight down with its grasp point at "
                   "x=0.15, y=-0.10, z=0.90, then close and open that gripper once, "
                   "then return both arms to where they started.")
    sim = FakeEnv(step_limit=300, instruction=instruction)
    task_env = FakeTaskEnv(sim, "smoke_test")
    t = time.time()
    deploy_mod.eval_one_episode(task_env, DirectClient(model))
    print(f"\nepisode ended after {time.time() - t:.0f}s, {sim.step_count} actions; results in {out}")


if __name__ == "__main__":
    main()
