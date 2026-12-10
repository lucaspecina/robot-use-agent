"""One RoboDojo episode: build the robot and the prompt, run the agent loop, wrap up."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ...agent.images import to_png
from ...agent.loop import LoopConfig, run_episode
from ...agent.prompt import build_prompt, knowledge_text
from ...agent.record import EpisodeRecorder
from ...llm.client import LLMClient
from .env import CAMERAS, EpisodeOver, status
from .robot import RESULT_TYPES, RoboDojoRobot

ROBOT_DESCRIPTION = "a dual-arm ARX-X5 robot in the RoboDojo benchmark (simulated)"
#: Actions sent after the model finishes, before the episode is ended. RoboDojo checks
#: one stage of a multi-stage task per action, and ending early counts as a failure
#: unless success already fired: a few still actions let a final stage register.
HOLD_ACTIONS_AT_END = 5


def task_card(robo: RoboDojoRobot, info: dict) -> str:
    s = robo.state()
    lines = ["# Task card",
             f"- task: {info.get('task_name', '?')}",
             f"- task instruction (authoritative): {robo.task!r}"]
    for arm in ("left", "right"):
        a = getattr(s, arm)
        lines += [f"- {arm} arm initial grasp point [x, y, z]: {a.tcp_pos} m",
                  f"- {arm} gripper initial pitch / yaw / roll: {a.pitch} / {a.yaw} / {a.roll} deg",
                  f"- {arm} gripper opening: {a.gripper:.2f} (1 = open, 0 = closed)"]
    lines += [f"- native action budget: {s.step_limit} (a motion call spends one or more)",
              f"- attached images: {', '.join(CAMERAS)}, the scene before any motion "
              "(what robo.image(...) returns now)"]
    return "\n".join(lines)


def play(bridge, out_dir: Path, llm: LLMClient, loop_config: LoopConfig,
         segmenter=None) -> dict:
    """Run one episode against `bridge` (already holding the first observation)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    obs = bridge.wait_first_observation(timeout=60)
    info = dict((obs.get("additional_info") or {}).get("rua") or {})
    robo = RoboDojoRobot(bridge, segmenter=segmenter)
    prompt = build_prompt(ROBOT_DESCRIPTION, RoboDojoRobot, RESULT_TYPES,
                          knowledge_text("robodojo"), task_card(robo, info))
    first_images = [(c, to_png(np.asarray(obs["vision"][c]["color"])[..., :3])) for c in CAMERAS]
    recorder = EpisodeRecorder(out_dir)
    result = run_episode(robo, llm, prompt, first_images, recorder, loop_config,
                         should_stop=lambda: bridge.over)
    # let the last stage of a multi-stage task register, then end the episode
    try:
        for _ in range(HOLD_ACTIONS_AT_END):
            if bridge.over:
                break
            robo._act({}, {})
    except EpisodeOver:
        pass
    bridge.finish()
    step, limit = status(bridge.observation())
    summary = {"status": result.status, "finish_status": result.finish_status,
               "cells": result.cells, "steps": step, "step_limit": limit,
               "usage": result.usage}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def play_program(bridge, out_dir: Path, program: str, segmenter=None) -> dict:
    """Run a fixed, hand-written program instead of the model (no LLM calls).

    For checking the robot in the real simulator before spending on the model.
    Cells are separated by lines starting with "# %%"; each runs in the same sandbox
    the model's cells run in, and its output is recorded the same way.
    """
    from ...agent.sandbox import Sandbox

    out_dir.mkdir(parents=True, exist_ok=True)
    bridge.wait_first_observation(timeout=60)
    robo = RoboDojoRobot(bridge, segmenter=segmenter)
    box = Sandbox(robo, max_output_chars=100_000)
    from ...kinematics import arx_x5
    box.namespace["KIN"] = arx_x5  # probes compare our kinematics with the simulator's
    recorder = EpisodeRecorder(out_dir)
    def has_code(chunk: str) -> bool:
        return any(line.strip() and not line.strip().startswith("#") for line in chunk.splitlines())

    cells = [c for c in program.split("\n# %%") if has_code(c)]
    for n, code in enumerate(cells, start=1):
        if bridge.over:
            break
        result = box.run(code)
        images = robo._take_shown_images()
        recorder.write_cell(n, code, result, [name for name, _ in images])
        recorder.write_cell_images(n, images)
        print(f"[program] cell {n}: {result.seconds:.1f}s error={result.error}\n{result.output}",
              flush=True)
    bridge.finish()
    step, limit = status(bridge.observation())
    summary = {"status": "program", "cells": len(cells), "steps": step, "step_limit": limit}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
